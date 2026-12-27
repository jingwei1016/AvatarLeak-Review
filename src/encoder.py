from __future__ import annotations

import numpy as np
from scipy.stats import norm
from collections import defaultdict
from sklearn.preprocessing import RobustScaler, QuantileTransformer
import torch
import time

STYLES = ("human", "anime", "furry")


def unit_rows(values, *, center=False):
    values = np.asarray(values, dtype=np.float32)
    if center:
        values = values - values.mean(axis=-1, keepdims=True)
    return (values / (np.linalg.norm(values, axis=-1, keepdims=True) + 1e-8)).astype(np.float32)


def source_mean(windows):
    z = windows.mean(1)
    z /= np.linalg.norm(z, axis=1, keepdims=True) + 1e-8
    return z.astype(np.float32)


def column_contiguous(values, batch=64):
    """Blocked C-to-Fortran copy; avoid a full-width strided transpose."""
    values = np.asarray(values)
    if values.flags.f_contiguous:
        return values
    output = np.empty(values.shape, dtype=values.dtype, order="F")
    for row in range(0, values.shape[0], 256):
        for start in range(0, values.shape[1], batch):
            output[row : row + 256, start : start + batch] = values[
                row : row + 256, start : start + batch
            ]
    return output


def row_contiguous(values, batch=64):
    values = np.asarray(values)
    if values.flags.c_contiguous:
        return values
    output = np.empty(values.shape, dtype=values.dtype, order="C")
    for row in range(0, values.shape[0], 256):
        for start in range(0, values.shape[1], batch):
            output[row : row + 256, start : start + batch] = values[
                row : row + 256, start : start + batch
            ]
    return output


class ColumnStyleScaler:
    """Same train-only scalers with column-contiguous marginal transforms.

    sklearn's marginal transforms work column by column.  Materialize that
    matrix in Fortran order, then use C order for the row L2 normalization and
    subsequent window encodings.  Parameters match the existing scaler classes.
    """

    def __init__(self, kind, device="cpu"):
        if kind not in ("rankgauss", "robust"):
            raise ValueError(kind)
        self.kind, self.models, self.device = kind, {}, torch.device(device)

    def fit(self, values, records):
        for style in STYLES:
            indices = np.asarray([i for i, r in enumerate(records) if r.style == style])
            if not len(indices):
                raise ValueError(f"fitting style missing: {style}")
            selected = column_contiguous(values[indices].reshape(-1, values.shape[-1]))
            model = (
                QuantileTransformer(
                    n_quantiles=128,
                    output_distribution="normal",
                    subsample=min(50000, len(selected)),
                    random_state=20260809,
                    copy=True,
                )
                if self.kind == "rankgauss"
                else RobustScaler(quantile_range=(10, 90))
            )
            started = time.perf_counter()
            if self.device.type == "cuda":
                print(f"  {self.kind} {style}: fitting {selected.shape}", flush=True)
            self.models[style] = model.fit(selected)
            if self.device.type == "cuda":
                print(
                    f"  {self.kind} {style}: fitted in {time.perf_counter() - started:.1f}s",
                    flush=True,
                )
        return self

    def transform(self, values, records):
        output = np.empty(values.shape, dtype=np.float32, order="C")
        for style in STYLES:
            indices = np.asarray(
                [i for i, r in enumerate(records) if r.style == style], dtype=int
            )
            if not len(indices):
                continue
            shape = values[indices].shape
            if self.kind == "rankgauss" and self.device.type == "cuda":
                started = time.perf_counter()
                transformed = quantile_gaussian_transform(
                    values[indices].reshape(-1, shape[-1]), self.models[style], self.device
                )
                transformed /= np.linalg.norm(transformed, axis=1, keepdims=True) + 1e-8
                output[indices] = transformed.reshape(shape)
                print(
                    f"  rankgauss {style}: transformed {len(indices)} sources in "
                    f"{time.perf_counter() - started:.1f}s",
                    flush=True,
                )
                continue
            selected = column_contiguous(values[indices].reshape(-1, shape[-1]))
            transformed = row_contiguous(self.models[style].transform(selected))
            transformed /= np.linalg.norm(transformed, axis=1, keepdims=True) + 1e-8
            output[indices] = transformed.reshape(shape)
        return output


def interpolate_columns(queries, knots, reference):
    """np.interp semantics, including duplicate/end knots, for batched columns."""
    indices = torch.searchsorted(knots.contiguous(), queries.contiguous(), right=True)
    lower = (indices - 1).clamp(0, knots.shape[1] - 1)
    upper = indices.clamp(0, knots.shape[1] - 1)
    x0, x1 = knots.gather(1, lower), knots.gather(1, upper)
    y0, y1 = reference[lower], reference[upper]
    delta = x1 - x0
    fraction = (queries - x0) / torch.where(delta != 0, delta, torch.ones_like(delta))
    return torch.where(lower == upper, y0, y0 + fraction * (y1 - y0))


@torch.no_grad()
def quantile_gaussian_transform(values, model, device, feature_batch=64):
    """Same fitted sklearn quantiles/boundaries; parallelize column interpolation.

    Fitting remains sklearn's exact implementation.  Match its float32 CDF
    assignment before inverse-normal conversion and its lower-bound precedence.
    The final row normalization is left to the existing NumPy calculation.
    """
    values = np.ascontiguousarray(values, dtype=np.float32)
    reference = torch.as_tensor(model.references_, dtype=torch.float64, device=device)
    lower_clip = float(norm.ppf(1e-7 - np.spacing(1)))
    upper_clip = float(norm.ppf(1 - (1e-7 - np.spacing(1))))
    output = np.empty_like(values)
    all_raw = torch.as_tensor(values, device=device)
    for start in range(0, values.shape[1], feature_batch):
        stop = min(start + feature_batch, values.shape[1])
        raw = all_raw[:, start:stop].T.contiguous()
        if torch.isinf(raw).any().item():
            raise ValueError("quantile transform requires finite values or NaN")
        queries = raw.to(torch.float64)
        knots = torch.as_tensor(
            np.ascontiguousarray(model.quantiles_[:, start:stop].T),
            dtype=torch.float64,
            device=device,
        )
        forward = interpolate_columns(queries, knots, reference)
        reverse = interpolate_columns(-queries, -knots.flip(1), -reference.flip(0))
        # sklearn writes interpolated probabilities into its float32 X_col
        # before calling norm.ppf.  Preserve that rounding point explicitly.
        probability = (0.5 * (forward - reverse)).to(torch.float32)
        upper = raw + 1e-7 > knots[:, -1:].to(torch.float32)
        lower = raw - 1e-7 < knots[:, :1].to(torch.float32)
        probability[upper] = 1.0
        probability[lower] = 0.0
        transformed = torch.special.ndtri(probability).clamp(lower_clip, upper_clip)
        transformed[torch.isnan(raw)] = torch.nan
        transformed[torch.isnan(knots).any(1), :] = torch.nan
        output[:, start:stop] = transformed.T.contiguous().cpu().numpy()
    return output


def restored_scaler(weights, prefix, kind):
    scaler = ColumnStyleScaler(kind)
    for style in ("human", "anime", "furry"):
        stem = f"{prefix}_{style}_"
        if kind == "robust":
            model = RobustScaler(quantile_range=(10, 90))
            model.center_ = weights[stem + "center"]
            model.scale_ = weights[stem + "scale"]
            model.n_features_in_ = len(model.center_)
        else:
            model = QuantileTransformer(output_distribution="normal", copy=True)
            model.quantiles_ = weights[stem + "quantiles"]
            model.references_ = weights[stem + "references"]
            model.n_quantiles_ = len(model.references_)
            model.n_features_in_ = model.quantiles_.shape[1]
        scaler.models[style] = model
    return scaler


def scaler_parameters(scaler, prefix):
    parameters = {}
    for style, model in scaler.models.items():
        fields = (
            ("quantiles_", "references_")
            if scaler.kind == "rankgauss"
            else ("center_", "scale_")
        )
        for field in fields:
            parameters[f"{prefix}_{style}_{field.rstrip('_')}"] = getattr(model, field)
    return parameters


def group_statistics(values, labels):
    groups = defaultdict(list)
    for index, label in enumerate(labels):
        groups[label].append(index)
    overall = values.mean(axis=0)
    between = np.zeros(values.shape[1], dtype=np.float64)
    within = np.zeros(values.shape[1], dtype=np.float64)
    for indices in groups.values():
        rows = values[np.asarray(indices)].astype(np.float64)
        mean = rows.mean(axis=0)
        between += len(rows) * (mean - overall) ** 2
        within += np.sum((rows - mean) ** 2, axis=0)
    group_count = len(groups)
    df_between = max(group_count - 1, 1)
    df_within = max(len(values) - group_count, 1)
    mean_within = within / df_within
    raw_ratio = between / np.maximum(within, 1e-10)
    f_score = (between / df_between) / np.maximum(mean_within, 1e-10)
    # Omega squared is an effect-size estimate that is much safer to compare
    # across labels with 2, 3, 5, 30, or 36 groups than raw B/W ratios.
    omega_squared = (between - df_between * mean_within) / np.maximum(
        between + within + mean_within, 1e-10
    )
    return raw_ratio, f_score, np.clip(omega_squared, 0.0, 1.0)


def cross_style_consistency(values, records):
    groups = defaultdict(list)
    for index, record in enumerate(records):
        groups[(record.user, record.style)].append(index)
    users = sorted({record.user for record in records}, key=str)
    prototypes = {
        key: values[np.asarray(indices)].mean(axis=0) for key, indices in groups.items()
    }
    same_rows, different_rows = [], []
    for left_pos, left_style in enumerate(STYLES):
        for right_style in STYLES[left_pos + 1 :]:
            available = [
                user
                for user in users
                if (user, left_style) in prototypes and (user, right_style) in prototypes
            ]
            if len(available) < 2:
                continue
            left = np.stack([prototypes[(u, left_style)] for u in available])
            right = np.stack([prototypes[(u, right_style)] for u in available])
            same_rows.append((left - right) ** 2)
            # Every cyclic offset supplies balanced different-user pairs.
            for shift in range(1, len(available)):
                different_rows.append((left - np.roll(right, shift, axis=0)) ** 2)
    same = np.concatenate(same_rows).mean(axis=0)
    different = np.concatenate(different_rows).mean(axis=0)
    margin = (different - same) / np.maximum(different + same, 1e-10)
    ratio = different / np.maximum(same, 1e-10)
    return same, different, margin, ratio


def invariant_order(source, records):
    _, _, user = group_statistics(source, [record.user for record in records])
    _, _, style = group_statistics(source, [record.style for record in records])
    _, _, avatar = group_statistics(
        source, [f"{record.style}:{record.avatar}" for record in records]
    )
    _, _, margin, _ = cross_style_consistency(source, records)
    score = user * np.maximum(margin, 0.0) / (1.0 + style + avatar)
    return np.argsort(score)[::-1], score


def gpu_stable_projection(values, records, rank, regularization, device):
    x = torch.from_numpy(values).to(device=device, dtype=torch.float64)
    center = x.mean(0)
    centered = x - center
    users = sorted({record.user for record in records}, key=str)
    user_map = {user: index for index, user in enumerate(users)}
    labels = torch.tensor(
        [user_map[record.user] for record in records],
        dtype=torch.long,
        device=device,
    )
    sums = torch.zeros(len(users), x.shape[1], dtype=x.dtype, device=device)
    sums.index_add_(0, labels, centered)
    counts = torch.bincount(labels, minlength=len(users)).to(x.dtype)
    means = sums / counts[:, None].clamp_min(1)
    between = (means * torch.sqrt(counts[:, None])).T @ (means * torch.sqrt(counts[:, None]))
    total = centered.T @ centered
    within = total - between
    within = 0.5 * (within + within.T)
    between = 0.5 * (between + between.T)
    scale = torch.trace(within) / max(within.shape[0], 1)
    within = within + regularization * torch.clamp(scale, min=1e-8) * torch.eye(
        within.shape[0], dtype=within.dtype, device=device
    )
    cholesky = torch.linalg.cholesky(within)
    first = torch.linalg.solve_triangular(cholesky, between, upper=False)
    whitened = torch.linalg.solve_triangular(cholesky, first.T, upper=False).T
    whitened = 0.5 * (whitened + whitened.T)
    eigenvalues, eigenvectors = torch.linalg.eigh(whitened)
    selected = eigenvectors[:, -rank:]
    projection = torch.linalg.solve_triangular(cholesky.T, selected, upper=True)
    return center.float().cpu().numpy(), projection.float().cpu().numpy()


def concat(parts, weights):
    weights = np.asarray(weights, dtype=np.float32)
    weights /= weights.sum()
    output = np.concatenate(
        [np.sqrt(weight) * part for part, weight in zip(parts, weights)], axis=-1
    )
    output /= np.linalg.norm(output, axis=-1, keepdims=True) + 1e-8
    return output.astype(np.float32)


def paired_covariances(source, windows, records, device):
    """Return center, paired-renderer nuisance, and between-user scatter."""
    x = torch.as_tensor(source, dtype=torch.float64, device=device)
    w = torch.as_tensor(windows, dtype=torch.float64, device=device)
    center = x.mean(0)
    groups = defaultdict(list)
    for index, record in enumerate(records):
        # App/session are used only to locate synchronized fit videos.
        groups[(record.user, record.session, record.app)].append(index)

    nuisance = torch.zeros((x.shape[1], x.shape[1]), dtype=x.dtype, device=device)
    nuisance_rows = 0
    paired_cells = 0
    for indices in groups.values():
        if len(indices) < 2:
            continue
        styles = {records[index].style for index in indices}
        avatars = {(records[index].style, records[index].avatar) for index in indices}
        if len(styles) < 2 or len(avatars) < 2:
            continue
        selected = w[torch.as_tensor(indices, dtype=torch.long, device=device)]
        residual = selected - selected.mean(0, keepdim=True)
        flat = residual.reshape(-1, residual.shape[-1])
        nuisance += flat.T @ flat
        nuisance_rows += len(flat)
        paired_cells += 1
    if not nuisance_rows:
        raise RuntimeError("no synchronized multi-style fit cells")
    nuisance /= nuisance_rows

    users = sorted({record.user for record in records}, key=str)
    user_means = []
    for user in users:
        indices = [i for i, record in enumerate(records) if record.user == user]
        user_means.append(x[indices].mean(0) - center)
    means = torch.stack(user_means)
    between = means.T @ means / max(len(means), 1)
    total = (x - center).T @ (x - center) / max(len(x), 1)
    return center, nuisance, between, total, paired_cells, nuisance_rows


def generalized_projection(center, nuisance, between, total, rank, regularization):
    dim = nuisance.shape[0]
    matrix = nuisance + regularization * total
    scale = torch.trace(matrix) / max(dim, 1)
    matrix = 0.5 * (matrix + matrix.T)
    matrix += (
        torch.clamp(scale, min=1e-8)
        * 1e-4
        * torch.eye(dim, dtype=matrix.dtype, device=matrix.device)
    )
    between = 0.5 * (between + between.T)
    chol = torch.linalg.cholesky(matrix)
    first = torch.linalg.solve_triangular(chol, between, upper=False)
    whitened = torch.linalg.solve_triangular(chol, first.T, upper=False).T
    whitened = 0.5 * (whitened + whitened.T)
    _, vectors = torch.linalg.eigh(whitened)
    selected = vectors[:, -rank:]
    projection = torch.linalg.solve_triangular(chol.T, selected, upper=True)
    return center.float().cpu().numpy(), projection.float().cpu().numpy()


def encode_selected(base, blink, records, p, blocks, geometry="paper"):
    if geometry not in ("paper", "l2"):
        raise ValueError("unknown projection geometry")
    centered = geometry == "paper"
    parts = {}
    mask = p["relation_input_mask"]
    definitions = [
        ("relation", "robust", base[:, :, mask], "general"),
        ("complete", "robust", base, "general"),
        ("paired", "rankgauss", base, "paired"),
        ("blink", "robust", blink, "blink"),
    ]
    for name, kind, raw, block in definitions:
        if block not in blocks:
            continue
        window = restored_scaler(p, name + "_scaler", kind).transform(raw, records)
        source = source_mean(window)
        if name == "relation":
            direct = (unit_rows(source, center=True), unit_rows(window, center=True))
        if name == "blink":
            source = source[:, p["blink_input_order"]]
            window = window[:, :, p["blink_input_order"]]
        stem = "paired_aligned" if name == "paired" else name
        c, m = p[stem + "_center"], p[stem + "_projection"]
        parts[name] = (
            unit_rows((source - c) @ m, center=centered),
            unit_rows((window - c) @ m, center=centered),
        )
    if "general" in blocks:
        parts["general"] = tuple(
            unit_rows(
                concat([direct[i], parts["relation"][i], parts["complete"][i]], [1, 1, 2]),
                center=centered,
            )
            for i in (0, 1)
        )
    weights = {"general": 3, "paired": 2, "blink": 2}
    return tuple(
        concat([parts[b][i] for b in blocks], [weights[b] for b in blocks]) for i in (0, 1)
    )


@torch.no_grad()
def score_variants(representations, left, right, device, batch_size=256):
    """Score each unique source pair once, then restore the formal trial order."""
    source_count = len(next(iter(representations.values()))[0])
    keys = np.asarray(left, np.int64) * source_count + right
    unique, inverse = np.unique(keys, return_inverse=True)
    unique_left, unique_right = unique // source_count, unique % source_count
    scores = {}
    for name, (source, windows) in representations.items():
        print(f"scoring {name}: {len(unique)} unique pairs / {len(left)} trials", flush=True)
        s = torch.as_tensor(np.ascontiguousarray(source), device=device)
        w = torch.as_tensor(np.ascontiguousarray(windows), device=device)
        output = []
        for start in range(0, len(unique), batch_size):
            li = torch.as_tensor(unique_left[start : start + batch_size], device=device)
            ri = torch.as_tensor(unique_right[start : start + batch_size], device=device)
            matrix = torch.bmm(w[li], w[ri].transpose(1, 2))
            local = 0.5 * (
                matrix.topk(min(2, matrix.shape[1]), dim=2).values.mean((1, 2))
                + matrix.topk(min(2, matrix.shape[1]), dim=1).values.mean((1, 2))
            )
            values = ((s[li] * s[ri]).sum(1) + 3 * local) / 4
            output.append(values.cpu().numpy())
        scores[name] = np.concatenate(output)[inverse]
    return scores, int(len(unique))

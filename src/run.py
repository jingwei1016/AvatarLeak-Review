"""Fit or evaluate an individual paper split. Predictions are written outside the immutable data."""

import argparse
import json
import numpy as np
import torch
from data import (
    OUT,
    EXP,
    DATA,
    FEATURES,
    records,
    arrays,
    check_split,
    archived_descriptors,
    style,
    styles,
    user,
    app,
    flag,
    omit_pairs,
)
import encoder as enc
import classification as cls
from reproduce import summary
from geometry import CLIP_LEN, ARCHIVE_LEN
from resample import descriptors

BLOCKS = ["general", "paired", "blink"]


def fit(base, blink, rec, device):
    """The selector, marginal transforms and four projections see training rows only."""
    p = {
        "relation_input_mask": np.array(
            [not k.startswith("point:") for k in FEATURES["general"]]
        )
    }
    selector = enc.ColumnStyleScaler("robust").fit(blink, rec)
    selected, _ = enc.invariant_order(enc.source_mean(selector.transform(blink, rec)), rec)
    p["selected"] = selected[:128]
    definitions = [
        ("relation", "robust", base[:, :, p["relation_input_mask"]], 8, 0.03),
        ("complete", "robust", base, 16, 1.0),
        ("paired", "rankgauss", base, 8, 0.3),
        ("blink", "robust", blink[:, :, p["selected"]], 8, 0.3),
    ]
    for name, kind, x, rank, ridge in definitions:
        print("Fitting", name, flush=True)
        scaler = enc.ColumnStyleScaler(kind).fit(x, rec)
        p.update(enc.scaler_parameters(scaler, name + "_scaler"))
        win = scaler.transform(x, rec)
        src = enc.source_mean(win)
        if name == "blink":
            order, _ = enc.invariant_order(src, rec)
            p["blink_input_order"] = order
            src = src[:, order]
        if name == "paired":
            cov = enc.paired_covariances(src, win, rec, device)
            center, matrix = enc.generalized_projection(*cov[:4], rank, ridge)
            name = "paired_aligned"
        else:
            center, matrix = enc.gpu_stable_projection(src, rec, rank, ridge, device)
        p[name + "_center"] = center
        p[name + "_projection"] = matrix
    return p


def encode(ids, xy, p, blocks):
    x, y = xy
    if y.shape[-1] == 482:
        y = y[:, :, p["selected"]]
    return enc.encode_selected(x, y, [records[i] for i in ids], p, blocks)


def endpoints(f, condition):
    pieces = []
    for path in sorted((DATA / "Conditions").glob(f"fold{f}_*.npz")):
        with np.load(path, allow_pickle=False) as z:
            if condition.startswith("end"):
                pieces.append((z["end_ids"], z[condition]))
            else:
                pieces.append(
                    (z["ids"], z["quality"][:, ["clean", "crf25", "crf40"].index(condition)])
                )
    if not pieces:
        raise FileNotFoundError("Install Conditions first")
    ids, values = [np.concatenate(v) for v in zip(*pieces)]
    return ids, (values[:, :, :656], values[:, :, 656:])


def open_run(args, q, ids, xy, p, blocks, device):
    f = args.fold
    name = args.condition
    l, r = q["left"], q["right"]
    mask = np.ones(len(l), bool)
    if name.startswith("end"):
        mask = q["duration"]
    elif name in ["clean", "crf25", "crf40"] or args.drop:
        mask = (app[l] != app[r]) & (style[l] != style[r])
    if args.exclude_flagged:
        mask = mask & omit_pairs(q)
    if args.quick:
        subset = np.flatnonzero(mask)[:128]
        mask = np.zeros(len(mask), bool)
        mask[subset] = True
    loc = np.full(len(records), -1, dtype=int)
    loc[ids] = np.arange(len(ids))
    a, b = loc[l[mask]], loc[r[mask]]
    if min(a.min(), b.min()) < 0:
        raise ValueError("Missing endpoint")
    rep = encode(ids, xy, p, blocks)
    result, _ = enc.score_variants({"model": rep}, a, b, device, 256)
    pred = result["model"]
    if not args.refit:
        key = "without_" + args.drop if args.drop else name
        expected = arrays(EXP / f"open_{f}_scores.npz")[key]
        if len(expected) == len(mask):
            expected = expected[mask]
        else:
            expected = expected[: len(pred)]
        print("Maximum absolute score error:", float(np.max(np.abs(pred - expected))))
        np.testing.assert_allclose(pred, expected, atol=2e-5, rtol=1e-5)
    if not args.quick:
        x = np.full(len(mask), np.nan)
        x[mask] = pred
        for label, scope in [
            ("Same application", app[l] == app[r]),
            ("Cross application", app[l] != app[r]),
        ]:
            if np.any(mask & scope):
                print(label)
                print(summary(q, x, mask & scope))
    return dict(rows=np.flatnonzero(mask), scores=pred)


def close_run(args, q, tr, te, train, test, p, blocks, device):
    _, labels = np.unique(user, return_inverse=True)
    if len(np.unique(labels[tr])) != 45:
        raise ValueError("Closed-world training requires all 45 candidate users")
    if args.baseline:
        fi = cls.common18_feature_indices(FEATURES["general"])

        def inp(x):
            return cls.prepare_common18(x, np.arange(len(x)), fi)

        (xa, xb), _ = cls.robust_scale(inp(train[0]), inp(test[0]))
        model = cls.fit_backbone(
            args.baseline, xa, labels[tr], args.seed, device, args.epochs or 80, 0.001
        )
        scores = cls.predict_backbone(model, xb, device)
    else:
        x = encode(tr, train, p, blocks)
        z = encode(te, test, p, blocks)
        model = cls.train_head(
            x,
            labels[tr],
            "mlp",
            float(q["lr"]),
            args.epochs or int(q["epochs"]),
            args.seed,
            device,
        )
        scores = cls.predict(model, z, device)
    ranks = 1 + (np.argsort(-scores, axis=1) == labels[te, None]).argmax(1)
    print(
        "Macro Top-1/3 (%)",
        np.mean(
            [[100 * (ranks[style[te] == s] <= k).mean() for k in (1, 3)] for s in styles],
            axis=0,
        ),
    )
    return dict(rows=te, ranks=ranks)


def main(a):
    torch.set_num_threads(a.threads)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    dev = torch.device(a.device)
    closed = a.task == "closed"
    if not 1 <= a.fold <= (3 if closed else 5):
        raise ValueError("Invalid fold")
    if a.baseline and (not closed or a.drop):
        raise ValueError("Baselines are separate closed-world models")
    if not a.archive_262:
        if a.condition not in ("full", "common", "seen") or a.quick:
            raise ValueError("Frozen checks, duration and codec archives require --archive-262")
        a.refit = not a.baseline
    elif a.refit and a.condition != "full":
        raise ValueError("Archive refits require the full condition")
    if a.exclude_flagged and not (a.refit or a.baseline):
        raise ValueError("Select --refit for removal on both sides")
    if (a.drop or closed) and a.condition != "full":
        raise ValueError("Use the full input protocol here")
    a.segment_frames = ARCHIVE_LEN if a.archive_262 else CLIP_LEN
    a.torch_version = str(torch.__version__)
    a.cuda_build = torch.version.cuda
    print(f"Segment length: {a.segment_frames} frames. Device: {dev}")
    load_features = archived_descriptors if a.archive_262 else descriptors
    if not closed and a.exposure != "unseen":
        raise ValueError("Use --condition seen for open-world seen appearances")
    if a.quick and (closed or a.refit):
        raise ValueError("Quick mode only checks archived encoders")
    name = f"closed_{a.exposure}_{a.fold}" if closed else f"open_{a.fold}"
    q = check_split(name)
    key = f"{a.condition}_{a.fold}" if a.condition in ("common", "seen") else name
    tr = q["train_seen" if a.condition == "seen" else "train"]
    te = q["test"]
    if a.exclude_flagged:
        tr, te = tr[flag[tr] == 0], te[flag[te] == 0]
    if a.condition.startswith("end") or a.condition in ("clean", "crf25", "crf40"):
        te, test = endpoints(a.fold, a.condition)
    else:
        test = load_features(te, common=a.condition == "common")
    if closed or a.refit:
        train = load_features(tr, common=a.condition == "common")
    blocks = [k for k in BLOCKS if k != {"avatar": "paired"}.get(a.drop, a.drop)]
    dest = (
        OUT
        / "runs"
        / f"segments_{a.segment_frames}"
        / (
            "_".join(
                map(
                    str,
                    [
                        key,
                        a.condition,
                        a.baseline or a.drop or "model",
                        a.seed,
                        "filtered" if a.exclude_flagged else "all",
                        "refit" if a.refit else "frozen",
                        a.epochs or "default",
                        "quick" if a.quick else "complete",
                    ],
                )
            )
        )
    )
    dest.mkdir(parents=True, exist_ok=True)
    if a.baseline:
        p = None
    elif a.refit:
        p = fit(*train, [records[i] for i in tr], dev)
        np.savez_compressed(dest / "params.npz", **p)
    else:
        p = arrays(EXP / (key + "_params.npz"))
    result = (
        close_run(a, q, tr, te, train, test, p, blocks, dev)
        if closed
        else open_run(a, q, te, test, p, blocks, dev)
    )
    np.savez_compressed(dest / "predictions.npz", **result)
    (dest / "options.json").write_text(json.dumps(vars(a), indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=["open", "closed"])
    parser.add_argument("--fold", type=int, default=1)
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--archive-262", action="store_true",
                        help="Use the historical 262-frame descriptor and model archives")
    parser.add_argument("--refit", action="store_true")
    parser.add_argument("--exclude-flagged", action="store_true")
    parser.add_argument(
        "--condition",
        choices=[
            "full",
            "common",
            "seen",
            "end_6p4",
            "end_10",
            "end_20",
            "end_40",
            "end_80",
            "clean",
            "crf25",
            "crf40",
        ],
        default="full",
    )
    parser.add_argument("--exposure", choices=["seen", "unseen"], default="unseen")
    parser.add_argument("--baseline", choices=["cnn", "cnn_lstm", "transformer", "stgcn"])
    parser.add_argument("--drop", choices=["avatar", "general", "blink"])
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--seed", type=int, default=101)
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--threads", type=int, default=2)
    main(parser.parse_args())

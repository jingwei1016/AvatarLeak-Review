"""Common-input implementations for Table IV. See METHODS.md for attribution."""

from __future__ import annotations
import argparse
import json
from data import PROTO
import functools
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from scipy.spatial import Delaunay
from data import DATA, EXP, OUT, records, arrays, check_split, flag, omit_pairs, app
from reproduce import summary
from geometry import ARCHIVE_LEN, CLIPS, CLIP_LEN, chunks, repair
from resample import observations, BATCH

BANK = DATA / "Baselines"


class Stage(nn.Module):
    def __init__(self, dilation, first=False):
        super().__init__()
        self.conv = nn.Conv1d(153 if first else 512, 512, 1 if first else 3, dilation=dilation)
        self.norm = nn.GroupNorm(32, 512)
        self.skip = 0 if first else dilation

    def forward(self, x):
        y = self.norm(self.conv(x))
        if self.skip:
            y = y + x[:, :, self.skip : -self.skip]
        return F.leaky_relu(y, 0.02)


class Fingerprint(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("pairs", torch.triu_indices(18, 18, offset=1))
        rates = [1] * 4 + [2] * 6 + [4] * 4
        self.network = nn.Sequential(
            *(Stage(d, i == 0) for i, d in enumerate(rates)), nn.Conv1d(512, 128, 3, dilation=4)
        )

    def forward(self, x):
        a, b = self.pairs
        d = torch.linalg.vector_norm(x[:, :, a] - x[:, :, b], dim=-1)
        return self.network(d.transpose(1, 2))


def graph_coordinates(points):
    # common18 indices: inner canthi 7,9; nose proxy 13.
    scale = torch.linalg.vector_norm(points[..., 7, :] - points[..., 9, :], dim=-1).clamp_min(
        1e-3
    )
    return (points - points[..., 13:14, :]) / scale[..., None, None]


def fitted_graph(points, indices):
    # Fit geometry only on supplied fitting sources. Bound memory explicitly.
    neutral = []
    for start in range(0, len(indices), 64):
        z = torch.from_numpy(np.asarray(points[indices[start : start + 64], ::32]).copy())
        neutral.append(graph_coordinates(z).median(1).values.numpy())
    shape = np.median(np.concatenate(neutral), axis=0)
    edges = set()
    for triangle in Delaunay(shape).simplices:
        for a in triangle:
            for b in triangle:
                if a != b:
                    edges.add((int(a), int(b)))
    adjacency = np.eye(18, dtype=np.float32)
    for a, b in edges:
        adjacency[a, b] = 1
    degree = adjacency.sum(1)
    adjacency = adjacency / np.sqrt(degree[:, None] * degree[None, :])
    return adjacency, np.asarray(sorted(edges), np.int64).T


class DenseGCN(nn.Module):
    def __init__(self, input_dim, output_dim):
        super().__init__()
        self.lin = nn.Linear(input_dim, output_dim, bias=False)
        self.bias = nn.Parameter(torch.zeros(output_dim))
        nn.init.xavier_uniform_(self.lin.weight)

    def forward(self, x, adjacency):
        return torch.einsum("vw,btwc->btvc", adjacency, self.lin(x)) + self.bias


class GraphAttention(nn.Module):
    def __init__(self, adjacency):
        super().__init__()
        self.register_buffer("adjacency", torch.as_tensor(adjacency, dtype=torch.float32))
        self.gcn1 = DenseGCN(2, 64)
        self.gcn2 = DenseGCN(64, 64)
        self.gcn3 = DenseGCN(64, 256)
        self.query = nn.Parameter(torch.randn(256))
        self.dropout = nn.Dropout(0.3)

    def forward(self, points):
        x = graph_coordinates(points)
        x = self.dropout(F.relu(self.gcn1(x, self.adjacency)))
        x = self.dropout(F.relu(self.gcn2(x, self.adjacency)))
        x = self.dropout(self.gcn3(x, self.adjacency)).mean(-2)
        attention = (x @ self.query).softmax(1)
        return F.normalize(torch.sum(x * attention[..., None], dim=1), dim=1)


def full_fingerprint_loss(pristine, shuffled, identities=8, anchor_clips=8):
    """Eqs1--5:16 candidate pull,56 same-target push,16 shuffled;5 times.

    Layout driver x16 clips. First8 use the batch's shared reference avatar;
    next8 are other avatars replaying the same8 real source motions. Only
    reference-target clips are anchors. The reference avatar is resampled
    each update, independently of driver. The identical reference clip
    is excluded from N: otherwise its exact self similarity permits a
    trivial clip-instance solution. There are15 effective positive videos
    per anchor from the16 candidate same-driver videos. This convention
    follows the text's comparison of two videos; official trainer is absent.
    """
    if pristine.shape != shuffled.shape or pristine.shape[0] != identities * 2 * anchor_clips:
        raise ValueError("expected128 clips as8drivers x(8reference+8cross-avatar)")
    views = 2 * anchor_clips
    dim = pristine.shape[1]
    clips = pristine.shape[2]
    p = pristine.reshape(identities, views, dim, clips).permute(0, 1, 3, 2)
    r = shuffled.reshape(identities, views, dim, clips).permute(0, 1, 3, 2)
    anchors = p[:, :anchor_clips].reshape(-1, dim)
    # Direct differences avoid catastrophic cancellation from common offsets.
    log_s = -torch.cdist(
        anchors, p.reshape(-1, dim), compute_mode="donot_use_mm_for_euclid_dist"
    ).square()
    log_r = -torch.cdist(
        anchors, r.reshape(-1, dim), compute_mode="donot_use_mm_for_euclid_dist"
    ).square()
    shape = (identities, anchor_clips, clips, identities, views, clips)
    log_s = log_s.reshape(shape).amax(-1)
    log_r = log_r.reshape(shape).amax(-1)
    ids = torch.arange(identities, device=p.device)
    same = ids[:, None, None, None, None] == ids[None, None, None, :, None]
    reference = torch.arange(views, device=p.device)[None, None, None, None, :] < anchor_clips
    other_clip = (
        torch.arange(anchor_clips, device=p.device)[None, :, None, None, None]
        != torch.arange(views, device=p.device)[None, None, None, None, :]
    )
    n = torch.logsumexp(log_s.masked_fill(~(same & other_clip), -torch.inf).flatten(-2), dim=-1)
    q = torch.logsumexp(log_s.masked_fill(~(~same & reference), -torch.inf).flatten(-2), dim=-1)
    r = torch.logsumexp(log_r.masked_fill(~same, -torch.inf).flatten(-2), dim=-1)
    return (torch.logsumexp(torch.stack([n, q, r]), dim=0) - n).mean()


class FullVideoSampler:
    def __init__(self, points, times, records, indices, seed):
        self.points, self.times, self.records = points, times, records
        self.segment_frames = times.shape[1] // CLIPS
        if points.shape[:2] != times.shape or times.shape[1] != CLIPS * self.segment_frames:
            raise ValueError("Mismatched point and timestamp banks")
        self.indices = np.asarray(indices, dtype=np.int64)
        self.rng = np.random.default_rng(seed)
        self.users = sorted({records[i].user for i in indices}, key=str)
        self.by_user = {
            u: np.asarray([i for i in indices if records[i].user == u]) for u in self.users
        }
        self.lookup = {
            (
                records[i].user,
                records[i].style,
                records[i].avatar,
                records[i].session,
                records[i].app,
            ): int(i)
            for i in indices
        }
        self.views = sorted({(records[i].style, records[i].avatar) for i in indices})
        self.conditions = sorted({(records[i].session, records[i].app) for i in indices})
        self.last_audit = None

    @functools.lru_cache(maxsize=32768)
    def starts(self, index, length, segment):
        a = np.asarray(self.times[index, segment * self.segment_frames : (segment + 1) * self.segment_frames])
        prefix = np.r_[0, np.cumsum(np.diff(a) != 1)]
        return np.flatnonzero(prefix[length - 1 :] - prefix[: len(a) - length + 1] == 0)

    def clip(self, index, length):
        for segment in self.rng.permutation(CLIPS):
            allowed = self.starts(int(index), length, int(segment))
            if len(allowed):
                start = int(segment) * self.segment_frames + int(self.rng.choice(allowed))
                return np.asarray(self.points[index, start : start + length]).copy()
        raise RuntimeError("no real contiguous clip: " + str(index))

    def paired_clip(self, left, right, length=75):
        for segment in self.rng.permutation(CLIPS):
            base = int(segment) * self.segment_frames
            a = self.starts(left, length, int(segment))
            b = self.starts(right, length, int(segment))
            ga = self.times[left, base + a]
            gb = self.times[right, base + b]
            common = np.intersect1d(ga, gb)
            if not len(common):
                continue
            start = int(self.rng.choice(common))
            ia = base + int(a[np.flatnonzero(ga == start)[0]])
            ib = base + int(b[np.flatnonzero(gb == start)[0]])
            ta = np.asarray(self.times[left, ia : ia + length])
            tb = np.asarray(self.times[right, ib : ib + length])
            if not np.array_equal(ta, tb) or not np.all(np.diff(ta) == 1):
                raise RuntimeError("paired real-frame alignment failed")
            return (
                np.asarray(self.points[left, ia : ia + length]).copy(),
                np.asarray(self.points[right, ib : ib + length]).copy(),
                start,
            )
        raise RuntimeError("no synchronous contiguous clip pair: " + str((left, right)))

    def fingerprint(self):
        users = self.rng.choice(self.users, 8, replace=False)
        available = [
            k
            for k, (style, avatar) in enumerate(self.views)
            if all(
                any((str(user), style, avatar, s, a) in self.lookup for s, a in self.conditions)
                for user in users
            )
        ]
        target_ids = self.rng.choice(available, 9, replace=False)
        reference = self.views[int(target_ids[0])]
        cross = [self.views[int(k)] for k in target_ids[1:]]
        pairs = []
        clips = []
        for user in users:
            own = []
            others = []
            for style, avatar in cross:
                eligible = [
                    c
                    for c in self.conditions
                    if (str(user), reference[0], reference[1], c[0], c[1]) in self.lookup
                    and (str(user), style, avatar, c[0], c[1]) in self.lookup
                ]
                if not eligible:
                    raise RuntimeError("insufficient paired training conditions")
                session, app = eligible[int(self.rng.integers(len(eligible)))]
                left = self.lookup[(str(user), reference[0], reference[1], session, app)]
                right = self.lookup[(str(user), style, avatar, session, app)]
                a, b, start = self.paired_clip(left, right)
                own.append(a)
                others.append(b)
                pairs.append(dict(left=left, right=right, global_start=start))
            clips.extend(own + others)
        self.last_audit = dict(
            users=users.tolist(),
            reference_avatar=list(reference),
            cross_avatars=[list(v) for v in cross],
            paired_sources=pairs,
        )
        return np.stack(clips)

    def triplets(self, anchors, length=50):
        positive = []
        negative = []
        for i in anchors:
            user = self.records[int(i)].user
            possible = self.by_user[user]
            p = int(self.rng.choice(possible))
            while p == i:
                p = int(self.rng.choice(possible))
            other = str(self.rng.choice([u for u in self.users if u != user]))
            positive.append(p)
            negative.append(int(self.rng.choice(self.by_user[other])))
        return np.stack([self.clip(int(i), length) for i in np.r_[anchors, positive, negative]])


def unit(x):
    y = x.astype(np.float64)
    n = np.linalg.norm(y, axis=-1, keepdims=True)
    assert n.min() > 0
    return y / n


def cosine(x, u, v):
    m = unit(x).mean(1)
    return (m @ m.T)[u, v]


def euclid(x, u, v):
    # Pool equivalent to cdist. Remove common offsets in float64, check with direct subtraction.
    z = x.astype(np.float64)
    z -= z.mean((0, 1))
    norm = (z * z).sum(-1)
    out = []
    for k in range(0, len(u), 96):
        a = u[k : k + 96]
        b = v[k : k + 96]
        aa = z[a]
        bb = z[b]
        d = norm[a, :, None] + norm[b, None, :] - 2 * (aa @ bb.transpose(0, 2, 1))
        assert d.min() > -1.0e-9
        out.append(-np.sqrt(np.maximum(d, 0)).mean((1, 2)))
    out = np.concatenate(out)
    for i in np.linspace(0, len(out) - 1, 30, dtype=int):
        direct = -np.linalg.norm(z[u[i], :, None, :] - z[v[i], None, :, :], axis=-1).mean()
        assert abs(out[i] - direct) < 1.0e-8, (out[i], direct)
    return out


def build_inputs(directory, length):
    """Construct matched coordinates and timestamps in a protocol-specific directory."""
    directory.mkdir(parents=True, exist_ok=True)
    z = arrays(BANK / "observation.npz")
    if length == ARCHIVE_LEN:
        fixed = np.concatenate([arrays(p)["points"] for p in sorted(BANK.glob("patch_*.npz"))])
        updates = dict(zip(z["idx"], fixed))
    shape = (len(records), CLIPS * length)
    temp = directory / "points.tmp"
    out = np.lib.format.open_memmap(temp, "w+", dtype="f", shape=(*shape, 18, 2))
    times = np.empty(shape, dtype=np.int32)
    for start in range(0, len(records), BATCH):
        if length == CLIP_LEN:
            for k, (_, px, idx) in enumerate(observations(start, z["times"]), start):
                extent = np.ptp(px, axis=1)
                scale = max(float(np.median(np.sqrt(extent[:, 0] * extent[:, 1]))), 1.0)
                out[k] = px / scale
                times[k] = idx
        else:
            track = arrays(DATA / "Landmarks" / f"batch_{start:05}.npz")
            for j, (a, b) in enumerate(zip(track["offset"], track["offset"][1:])):
                k = start + j
                if k in updates:
                    px = updates[k]
                else:
                    raw = track["points"][a:b]
                    px = np.concatenate(chunks(repair(raw, np.isfinite(raw).all(2)), ARCHIVE_LEN))
                out[k] = px / z["scale"][k]
                times[k] = z["times"][k]
    out.flush()
    del out
    np.save(directory / "times.npy", times)
    temp.replace(directory / "points.npy")


def fit(a, points, tr, budget, device):
    f = a.method == "fingerprint"
    seed = 20261205 + a.seed + 100 * a.fold + 1
    torch.manual_seed(seed)
    sampler = FullVideoSampler(
        points, np.load(a.directory / "times.npy", mmap_mode="r"), records, tr, seed + 31
    )
    net = (Fingerprint() if f else GraphAttention(fitted_graph(points, tr)[0])).to(device)
    config = json.loads((PROTO / "graph.json").read_text())[f"{a.fold}_{a.seed}"]
    lr = 1e-4 if f else config["base_learning_rate"]
    if not f:
        assert config["selected_epoch"] == budget
    opt = torch.optim.Adam(net.parameters(), lr=lr, weight_decay=0 if f else 1e-5)
    for i in range(a.steps or budget):
        if f:
            opt.zero_grad(set_to_none=True)
            x = torch.from_numpy(sampler.fingerprint()).to(device)
            order = torch.stack([torch.randperm(75, device=device) for _ in x])
            shuffled = x[torch.arange(len(x), device=device)[:, None], order]
            loss = full_fingerprint_loss(net(x), net(shuffled))
            loss.backward()
            opt.step()
        else:
            if i == 100:
                opt.param_groups[0]["lr"] = lr * 0.1
            order = sampler.rng.permutation(tr)
            for begin in range(0, len(tr), 1024):
                group = order[begin : begin + 1024]
                opt.zero_grad(set_to_none=True)
                for pos in range(0, len(group), 64):
                    batch = group[pos : pos + 64]
                    z = net(torch.from_numpy(sampler.triplets(batch)).to(device))
                    loss = F.triplet_margin_loss(*z.chunk(3), margin=0.1)
                    (loss * (len(batch) / len(group))).backward()
                opt.step()
        if i == 0 or (i + 1) % 100 == 0:
            print(i + 1, float(loss.detach()), flush=True)
    return net


def infer(net, points, ids, fp, device):
    length = points.shape[1] // CLIPS
    span = 75 if fp else 50
    offsets = np.arange(0, length - span + 1, span)
    if offsets[-1] != length - span:
        offsets = np.append(offsets, length - span)
    start = (np.arange(CLIPS)[:, None] * length + offsets).ravel()
    indices = start[:, None] + np.arange(span)
    out = []
    net.eval()
    with torch.no_grad():
        for j in range(0, len(ids), 4):
            z = points[ids[j : j + 4]][:, indices].copy()
            x = net(torch.from_numpy(z.reshape(-1, *z.shape[-3:])).to(device))
            if fp:
                x = x.transpose(1, 2)
            out.append(x.cpu().numpy().reshape(len(z), -1, 128 if fp else 256))
    return np.concatenate(out)


def main(a):
    torch.set_num_threads(2)
    length = ARCHIVE_LEN if a.archive_262 else CLIP_LEN
    print(f"Segment length: {length} frames. Device: {a.device}")
    a.directory = OUT / f"segments_{length}" / "talking"
    if a.build_inputs:
        build_inputs(a.directory, length)
        return
    if not a.archive_262 and (a.forward or not a.refit):
        raise ValueError("Use --refit for 256-frame training or --archive-262 for frozen checks")
    q = check_split("open_" + str(a.fold))
    name = f"{a.method}_{a.fold}_{a.seed}"
    path = BANK / (name + "_model.npz")
    te = q["test"]
    fp = a.method == "fingerprint"
    if a.forward or a.refit:
        pts = np.load(a.directory / "points.npy", mmap_mode="r")
        if pts.shape != (len(records), CLIPS * length, 18, 2):
            raise ValueError("Wrong input shape. Rebuild the point bank.")
        device = torch.device(a.device)
        if a.archive_262:
            state = arrays(path)
            budget = int(state.pop("budget"))
        else:
            config = json.loads((PROTO / "graph.json").read_text())[f"{a.fold}_{a.seed}"]
            budget = 100000 if fp else config["selected_epoch"]
        if a.refit:
            tr = q["train"]
            if a.exclude_flagged:
                tr = tr[flag[tr] == 0]
            net = fit(a, pts, tr, budget, device)
            np.savez_compressed(
                a.directory / (name + "_refit.npz"),
                **{k: v.cpu().numpy() for k, v in net.state_dict().items()},
            )
        else:
            net = Fingerprint() if fp else GraphAttention(state["adjacency"])
            net.load_state_dict({k: torch.from_numpy(v) for k, v in state.items()})
            net.to(device)
        x = infer(net, pts, te[:4] if a.quick else te, fp, device)
        if a.quick:
            if not a.refit:
                expected = arrays(BANK / (name + "_0000.npz"))["x"][:4]
                print("Maximum embedding error", np.abs(x - expected).max())
                np.testing.assert_allclose(x, expected, atol=5e-4, rtol=1e-4)
            print("Embedding shape", x.shape)
            return
    else:
        x = np.concatenate(
            [arrays(BANK / f"{name}_{j:04}.npz")["x"] for j in range(0, len(te), 750)]
        )
    left, right = [np.searchsorted(te, q[k]) for k in ("left", "right")]
    key, idx = np.unique(left * len(te) + right, return_inverse=True)
    if a.quick:
        key = key[:96]
    score = (euclid if fp else cosine)(x, key // len(te), key % len(te))
    if a.quick:
        print("Scored", len(score), "unique pairs")
        return
    score = score[idx]
    if not (a.refit or a.forward):
        ref = arrays(EXP / f"baselines_{a.fold}.npz")[a.method + str(a.seed)]
        np.testing.assert_allclose(score, ref, atol=1e-6, rtol=1e-6)
    keep = app[q["left"]] != app[q["right"]]
    if a.exclude_flagged:
        keep &= omit_pairs(q)
    print(summary(q, score, keep))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive-262", action="store_true")
    parser.add_argument("--build-inputs", action="store_true")
    parser.add_argument("--fold", type=int, choices=range(1, 6), default=1)
    parser.add_argument("--seed", type=int, choices=[0, 1], default=0)
    parser.add_argument("--method", choices=["fingerprint", "graph"], default="graph")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--forward", action="store_true")
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--refit", action="store_true")
    parser.add_argument("--exclude-flagged", action="store_true")
    parser.add_argument("--steps", type=int)
    main(parser.parse_args())

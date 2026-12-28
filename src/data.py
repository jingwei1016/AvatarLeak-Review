"""Portable review data. No pickle, network or project-specific dependencies."""

from pathlib import Path
from types import SimpleNamespace
import os
import json
import csv
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = Path(os.environ.get("AVATARLEAK_DATA", ROOT / "data")).expanduser().resolve()
PROTO = ROOT / "protocol"
OUT = ROOT / "results"
EXP = DATA / "Experiments"
FEATURES = json.loads((PROTO / "features.json").read_text())
INDEX = Path(os.environ.get("AVATARLEAK_PROTOCOL", PROTO)).expanduser().resolve()
if not (INDEX / "records.csv").is_file():
    raise SystemExit(
        "This command requires the private study index. Set AVATARLEAK_PROTOCOL "
        "to its directory or run python src/demo.py for the synthetic example."
    )
with (INDEX / "records.csv").open() as stream:
    records = [SimpleNamespace(**r, user=r["participant"]) for r in csv.DictReader(stream)]
assert len(records) == 20222 and all(int(r.id) == i for i, r in enumerate(records))
user, style, avatar, app, session, flag = [
    np.array(
        [int(getattr(r, k)) if k in ("session", "flag") else getattr(r, k) for r in records]
    )
    for k in ("user", "style", "avatar", "app", "session", "flag")
]
styles = ["human", "anime", "furry"]


def arrays(path):
    if not path.is_file():
        raise FileNotFoundError(f"{path} is absent. Check the data installation in README.md.")
    with np.load(path, allow_pickle=False) as z:
        return dict(z)


def check_split(name):
    q = arrays(INDEX / (name + ".npz"))
    train, test = q["train"], q["test"]
    assert not np.intersect1d(train, test).size
    if name.startswith("closed"):
        assert np.all(session[train] == 1) and np.all(session[test] == 2)
        assert len(set(user[train])) == 45 and set(user[test]) == set(user[train])
        assert len(set(avatar[train]) & set(avatar[test])) == (15 if "_seen_" in name else 0)
    else:
        assert len(set(user[train])) == 36 and len(set(user[test])) == 9
        assert set(user[train]).isdisjoint(user[test])
        assert set(avatar[train]).isdisjoint(avatar[test])
        assert set(user[train]) == set(user[q["train_seen"]])
        assert set(avatar[test]) <= set(avatar[q["train_seen"]])
        assert np.all(np.isin(q["left"], test)) and np.all(np.isin(q["right"], test))
        l, r, y = q["left"], q["right"], q["label"]
        assert np.all(session[l] == 1) and np.all(session[r] == 2)
        assert np.array_equal(user[l] == user[r], y.astype(bool))
        assert np.all(y[::2] == 1) and np.all(y[1::2] == 0)
        assert np.array_equal(l[::2], l[1::2])
        for c in [app, avatar]:
            assert np.array_equal(c[r[::2]], c[r[1::2]])
    for t in styles:
        assert len(set(avatar[test][style[test] == t])) == 5
        assert len(set(avatar[train][style[train] == t])) == 10
    return q


def omit_pairs(q):
    bad = (flag[q["left"]] > 0) | (flag[q["right"]] > 0)
    return ~np.repeat(bad.reshape(-1, 2).any(1), 2)


def archived_descriptors(ids, common=False):
    """Load only requested rows. Common uses the Table IV matched input."""
    ids = np.asarray(ids)
    x = np.empty((len(ids), 12, 656), np.float32)
    b = np.empty((len(ids), 12, 482), np.float32)
    for start in np.unique(ids // 600 * 600):
        ix = np.flatnonzero(ids // 600 * 600 == start)
        z = arrays(DATA / "Descriptors" / f"batch_{start:05}.npz")
        x[ix] = z["base"][ids[ix] - start]
        b[ix] = z["blink"][ids[ix] - start]
    if common:
        for start in np.unique(ids // 500 * 500):
            ix = np.flatnonzero(ids // 500 * 500 == start)
            z = arrays(DATA / "Conditions" / f"common_{start:05}.npz")
            b[ix] = z["blink"][ids[ix] - start]
            _, where, source = np.intersect1d(ids, z["replace"] + start, return_indices=True)
            x[where] = z["base"][source]
    return x, b


def check_landmarks(limit=3):
    """Check the original private landmark and descriptor archives only."""
    from features import extract
    from geometry import ARCHIVE_LEN, repair

    tested = 0
    worst = np.zeros(2)
    if limit < 0:
        raise ValueError("Choose a nonnegative limit")
    for start in range(0, len(records), 90):
        z = arrays(DATA / "Landmarks" / f"batch_{start:05}.npz")
        pts = z["points"]
        ids = np.arange(start, start + len(z["offset"]) - 1)
        if limit:
            ids = (
                np.asarray([np.flatnonzero(style == s)[0] for s in styles])
                if limit == 3
                else ids[:limit]
            )
            if limit != 3 and limit > len(ids):
                raise ValueError("For a full check use --limit 0")
        x, b = archived_descriptors(ids)
        for j, i in enumerate(ids):
            pos = int(i) // 90 * 90
            if (
                pos != start
                and j == 0
                or (limit == 3 and j > 0 and pos != int(ids[j - 1]) // 90 * 90)
            ):
                z = arrays(DATA / "Landmarks" / f"batch_{pos:05}.npz")
                pts = z["points"]
            a, e = z["offset"][i - pos : i - pos + 2]
            raw = pts[a:e]
            track = repair(raw, np.isfinite(raw).all(2))
            base, blink = extract(
                track, FEATURES["general"], FEATURES["blink"], segment_frames=ARCHIVE_LEN
            )
            for k, (pred, ref) in enumerate(((base, x[j]), (blink, b[j]))):
                worst[k] = max(worst[k], np.max(np.abs(pred - ref)))
                np.testing.assert_allclose(pred, ref, atol=1e-5, rtol=1e-5)
            tested += 1
        if limit:
            break
    print("Records checked:", tested, "maximum absolute errors:", worst)


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument(
        "--limit",
        type=int,
        default=3,
        help="Default: one example of each type. Zero checks all.",
    )
    check_landmarks(p.parse_args().limit)

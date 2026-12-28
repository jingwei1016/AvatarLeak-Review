"""Build fresh 256-frame observations from private landmark tracks and timestamps."""
import argparse

import numpy as np

from data import DATA, OUT, FEATURES, arrays, records
from geometry import CLIP_LEN, CLIPS, observation
from features import extract, blink_signature_selected

CACHE = OUT / f"segments_{CLIP_LEN}"
BATCH = 90


def observations(start, times):
    z = arrays(DATA / "Landmarks" / f"batch_{start:05}.npz")
    for j, (a, b) in enumerate(zip(z["offset"], z["offset"][1:])):
        i = start + j
        raw = z["points"][a:b]
        yield observation(raw, records[i].style, times[i])


def save_batch(start, times):
    base, blink, common = [], [], []
    for track, matched, _ in observations(start, times):
        x, b = extract(track, FEATURES["general"], FEATURES["blink"])
        base.append(x)
        blink.append(b)
        # General features use the same sampled windows. Only sequence-level
        # normalization and statistics of the blink branch change.
        common.append(blink_signature_selected(matched, FEATURES["blink"]))
    n = min(BATCH, len(records) - start)
    values = dict(base=np.asarray(base), blink=np.asarray(blink), common=np.asarray(common))
    for key, value in values.items():
        if value.shape != (n, 12, 656 if key == "base" else 482) or not np.isfinite(value).all():
            raise ValueError(f"Invalid {key} in batch {start}")
    CACHE.mkdir(parents=True, exist_ok=True)
    path = CACHE / f"batch_{start:05}.npz"
    tmp = path.with_suffix(".tmp")
    with tmp.open("wb") as file:
        np.savez(file, segment_frames=CLIP_LEN, **values)
    tmp.replace(path)


def descriptors(ids, common=False):
    ids = np.asarray(ids)
    x = np.empty((len(ids), 12, 656), np.float32)
    b = np.empty((len(ids), 12, 482), np.float32)
    for start in np.unique(ids // BATCH * BATCH):
        path = CACHE / f"batch_{start:05}.npz"
        if not path.is_file():
            raise FileNotFoundError(f"Missing {path.name}. Run python src/resample.py first.")
        ix = np.flatnonzero(ids // BATCH * BATCH == start)
        with np.load(path, allow_pickle=False) as z:
            if int(z["segment_frames"]) != CLIP_LEN:
                raise ValueError("Descriptor sampling mismatch")
            x[ix] = z["base"][ids[ix] - start]
            b[ix] = z["common" if common else "blink"][ids[ix] - start]
    return x, b


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-only", action="store_true", help="Validate all frame mappings")
    args = parser.parse_args()
    times = arrays(DATA / "Baselines" / "observation.npz")["times"]
    for start in range(0, len(records), BATCH):
        if args.check_only:
            for _, matched, idx in observations(start, times):
                if (matched.shape != (CLIPS * CLIP_LEN, 18, 2)
                        or not np.isfinite(matched).all()
                        or not np.all(np.diff(idx.reshape(CLIPS, CLIP_LEN)) == 1)):
                    raise ValueError(f"Invalid frame selection in batch {start}")
        else:
            save_batch(start, times)
        if start % (25 * BATCH) == 0:
            print("Processed batch starting at", start, flush=True)
    print("Checked" if args.check_only else "Prepared", len(records), "records")


if __name__ == "__main__":
    main()

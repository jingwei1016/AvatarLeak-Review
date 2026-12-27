"""Check anonymized fold membership, matched trials and released file hashes."""

import argparse
import hashlib
import json
import numpy as np
from data import (
    ROOT,
    DATA,
    check_split,
    style,
    user,
    avatar,
    session,
    app,
    flag,
    records,
)


def sha(path):
    d = hashlib.sha256()
    with path.open("rb") as fp:
        for chunk in iter(lambda: fp.read(2**20), b""):
            d.update(chunk)
    return d.hexdigest()


def verify():
    assert len(set(user)) == 45 and len(set(avatar)) == 45
    assert len(set(zip(user, session, app, avatar))) == len(records)
    assert len(set(app)) == 5 and np.sum(flag > 0) == 539
    assert len(set(flag)) == 7
    assert all(len(set(avatar[style == t])) == 15 for t in set(style))
    for exposure in ["seen", "unseen"]:
        s = [check_split(f"closed_{exposure}_{i}") for i in range(1, 4)]
        assert set(np.concatenate([d["test"] for d in s])) == set(np.where(session == 2)[0])
    test_users = set()
    test_avatars = []
    hits = []
    n = nd = nv = 0
    for f in range(1, 6):
        q = check_split(f"open_{f}")
        train, test = q["train"], q["test"]
        assert test_users.isdisjoint(user[test])
        test_users.update(user[test])
        test_avatars.append(set(avatar[test]))
        src = set(flag[train]) - {0}
        hits.append(sum(int(a in src) for a in flag[test]))
        l, r = q["left"], q["right"]
        hard = (style[l] != style[r]) & (app[l] != app[r])
        assert np.all(~q["duration"] | hard)
        n += hard.sum()
        nd += q["duration"].sum()
        nv += len(test)
    assert all(v == test_avatars[0] for v in test_avatars) and len(test_users) == 45
    assert hits == [30, 15, 0, 0, 15] and (nv, n, nd) == (6739, 2145920, 2143360)
    print("Split and trial checks passed. Test rows with a source flag also in training:", hits)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--all", action="store_true", help="Require all optional data packages")
    parser.add_argument("--protocol-only", action="store_true")
    args = parser.parse_args()
    if not __debug__:
        raise RuntimeError("Run without -O for validation.")
    verify()
    if not args.protocol_only:
        for pack, items in json.loads((ROOT / "manifest.json").read_text()).items():
            paths = [DATA / k for k in items]
            if not args.all and pack != "Experiments" and not any(p.exists() for p in paths):
                print("Optional bundle absent:", pack)
                continue
            for k, path in zip(items, paths):
                if not path.is_file() or sha(path) != items[k]:
                    raise ValueError(f"Check {path}")
            print(pack, len(items), "files verified.")

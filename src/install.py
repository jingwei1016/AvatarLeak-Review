"""Extract known review shards locally after checking each file against manifest.json."""

from pathlib import Path
import argparse, hashlib, json, zipfile
from data import DATA, ROOT
from verify import sha


def install(path, mapping):
    targets = mapping[path.stem]
    with zipfile.ZipFile(path) as z:
        if sorted(z.namelist()) != sorted("data/" + k for k in targets):
            raise ValueError(f"Unexpected contents in {path.name}")
        for key, digest in targets.items():
            dest = DATA / key
            dest.parent.mkdir(parents=True, exist_ok=True)
            if dest.exists():
                if sha(dest) != digest:
                    raise ValueError(f"Existing file differs: {dest}")
                continue
            content = z.read("data/" + key)
            if hashlib.sha256(content).hexdigest() != digest:
                raise ValueError(key)
            with dest.open("xb") as out:
                out.write(content)
    print("Verified and installed", path.name)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archives", nargs="+", type=Path)
    args = p.parse_args()
    mapping = json.loads((ROOT / "manifest.json").read_text())
    for path in args.archives:
        install(path, mapping)

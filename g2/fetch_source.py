"""Retrieve only the content-addressed NVIDIA RULER inputs recorded for G2."""

import argparse
import hashlib
import json
from pathlib import Path
import urllib.request

from common import RULER_DIR, RUN_ROOT


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dest", type=Path, default=RULER_DIR)
    args = parser.parse_args()
    source = json.loads((RUN_ROOT / "ruler-source.json").read_text())
    for name, expected in source["files"].items():
        p = args.dest / name
        if p.exists():
            data = p.read_bytes()
        else:
            url = f"https://raw.githubusercontent.com/NVIDIA/RULER/{source['commit']}/{name}"
            with urllib.request.urlopen(url, timeout=30) as result:
                data = result.read()
        if hashlib.sha256(data).hexdigest() != expected:
            raise ValueError(f"source hash mismatch: {name}")
        if not p.exists():
            p.parent.mkdir(parents=True, exist_ok=True)
            with p.open("xb") as f:
                f.write(data)
    print("RULER source files verified", len(source["files"]))


if __name__ == "__main__":
    main()

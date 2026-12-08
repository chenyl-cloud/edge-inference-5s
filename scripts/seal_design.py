"""Record the hash of each artifact that defines a prepared benchmark run."""

import hashlib
import json
import os
from pathlib import Path


def main():
    root = Path(os.environ.get("EDGE_RUN_ROOT", "runs/G2-20261208"))
    paths = [
        Path("g1/config.json"),
        *(
            Path("g2") / name
            for name in (
                "common.py",
                "design.py",
                "engine.py",
                "freeze.py",
                "run.py",
                "design.json",
                "analysis-plan.md",
            )
        ),
        root / "ruler-source.json",
        root / "frozen.json",
        *(
            root / "formal-design" / name
            for name in ("gold.jsonl", "public.jsonl", "schedule.json")
        ),
    ]
    manifest = {str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in paths}
    with (root / "formal-seal.json").open("x", encoding="utf-8") as stream:
        json.dump(manifest, stream, indent=2, ensure_ascii=False)
        stream.write("\n")


if __name__ == "__main__":
    main()

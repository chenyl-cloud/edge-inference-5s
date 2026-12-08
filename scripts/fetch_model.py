"""Fetch and verify the recorded Hugging Face assets."""

import argparse
import hashlib
import json
import os
import shutil
import tempfile
import urllib.request
from pathlib import Path

TOKENIZER_FILES = ("config.json", "tokenizer.json", "tokenizer_config.json", "LICENSE")


def digest(path):
    checksum = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(8 * 1024 * 1024), b""):
            checksum.update(chunk)
    return checksum.hexdigest()


def fetch(base, directory, name, expected, check_only):
    destination = directory / name
    if not destination.is_file() and not check_only:
        temporary = None
        try:
            with tempfile.NamedTemporaryFile(
                dir=directory, prefix=".download-", delete=False
            ) as sink:
                temporary = Path(sink.name)
                with urllib.request.urlopen(
                    f"{base}/{name}?download=true", timeout=120
                ) as response:
                    shutil.copyfileobj(response, sink, length=8 * 1024 * 1024)
            if digest(temporary) != expected:
                raise ValueError(f"Downloaded asset failed SHA-256 verification: {name}")
            try:
                os.link(temporary, destination)
            except FileExistsError:
                pass
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)
    if not destination.is_file() or digest(destination) != expected:
        raise ValueError(f"Missing asset or SHA-256 mismatch: {destination}")
    print(f"Verified {name}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dest", type=Path, default=Path(os.environ.get("EDGE_MODEL_DIR", ".cache/model"))
    )
    parser.add_argument("--tokenizer-only", action="store_true")
    parser.add_argument(
        "--check", action="store_true", help="Verify existing files without downloading"
    )
    args = parser.parse_args()
    config = json.loads(Path("g1/config.json").read_text())
    base = f"https://huggingface.co/{config['model']}/resolve/{config['revision']}"
    files = config["model_files_sha256"]
    if not args.check:
        args.dest.mkdir(parents=True, exist_ok=True)
    for name in TOKENIZER_FILES if args.tokenizer_only else files:
        fetch(base, args.dest, name, files[name], args.check)


if __name__ == "__main__":
    main()

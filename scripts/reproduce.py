"""Verify the artifact and reconstruct its deterministic results on a CPU."""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
HARDWARE = Path("runs/G1-20261208")
BENCHMARK = Path("runs/G2-20261208")
RESULT_FILES = (
    "requests.csv",
    "cells.csv",
    "pairs.csv",
    "representative-timing.csv",
    "summary.json",
    "blocks.csv",
)
DESIGN_FILES = {
    "dev-design": ("public.jsonl", "gold.jsonl", "calibration.json", "schedule.json"),
    "formal-design": ("public.jsonl", "gold.jsonl", "schedule.json"),
}


def run(script, *args, env, **kwargs):
    return subprocess.run(
        [sys.executable, "-B", script, *map(str, args)], cwd=ROOT, env=env, check=True, **kwargs
    )


def exact(reproduced, recorded):
    if reproduced.read_bytes() != (ROOT / recorded).read_bytes():
        raise ValueError(f"Byte comparison failed: {recorded}")


def reproduce(env, scratch, rebuild_design):
    goldenv = dict(env, EDGE_RUN_ROOT=str(BENCHMARK))
    hardware = run("g1/verify.py", HARDWARE, env=env, stdout=subprocess.PIPE).stdout
    if hardware != (ROOT / HARDWARE / "checks.json").read_bytes():
        raise ValueError("GPU evidence recount differs from checks.json")
    print("GPU evidence recount matched", flush=True)

    scored = scratch / "scored"
    run("g2/score.py", scored, env=goldenv)
    run("g2/telemetry.py", scored / "blocks.csv", env=goldenv)
    for name in RESULT_FILES:
        exact(scored / name, BENCHMARK / "scored" / name)
    print(f"{len(RESULT_FILES)} benchmark tables matched byte for byte", flush=True)

    hardware_replay = scratch / "hardware-replay.json"
    run(
        "validation/compare_hardware_replay.py",
        "--out",
        hardware_replay,
        env=env,
        stdout=subprocess.DEVNULL,
    )
    exact(hardware_replay, Path("validation/records/hardware-replay-comparison.json"))

    audit = scratch / "benchmark-audit.json"
    run("validation/audit_benchmark.py", "--out", audit, env=goldenv, stdout=subprocess.DEVNULL)
    actual = json.loads(audit.read_text())
    reference = json.loads((ROOT / "validation/records/benchmark-audit.json").read_text())
    # The distribution design manifest has no administrative approval entry.
    if actual.pop("seal_count") != len(
        json.loads((ROOT / BENCHMARK / "formal-seal.json").read_text())
    ):
        raise ValueError("Unexpected number of verified design files")
    reference.pop("seal_count")
    if actual != reference or actual["req_errors_count"] != 0:
        raise ValueError("Independent benchmark audit differs from the recorded audit")
    print("Independent audit matched all 384 formal requests", flush=True)

    if rebuild_design:
        design = scratch / "design"
        design.mkdir()
        for name in ("ruler-source.json", "wordlist-sources.json", "frozen.json"):
            (design / name).write_bytes((ROOT / BENCHMARK / name).read_bytes())
        design_env = dict(env, EDGE_RUN_ROOT=str(design))
        for phase in ("dev", "formal"):
            run("g2/design.py", phase, env=design_env)
        for folder, files in DESIGN_FILES.items():
            for name in files:
                exact(design / folder / name, BENCHMARK / folder / name)
        print(
            f"{sum(map(len, DESIGN_FILES.values()))} design files matched byte for byte", flush=True
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--regenerate-design", action="store_true", help="Rebuild all 108 inputs and both schedules"
    )
    args = parser.parse_args()
    env = dict(
        os.environ,
        HF_HUB_OFFLINE="1",
        PYTHONNOUSERSITE="1",
        PYTHONHASHSEED="0",
        PYTHONDONTWRITEBYTECODE="1",
        TOKENIZERS_PARALLELISM="false",
    )
    run("scripts/verify_release.py", env=env)
    with TemporaryDirectory(prefix="edge-inference-recount-") as temporary:
        reproduce(env, Path(temporary), args.regenerate_design)


if __name__ == "__main__":
    main()

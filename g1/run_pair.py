"""Launch paired GPU cache-path probes. Evidence is never overwritten or shared between processes."""

import argparse
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def power():
    root = Path("/sys/class/power_supply")
    return {
        str(f.relative_to(root)): f.read_text().strip()
        for f in [root / "AC1/online", root / "BAT1/status"]
        if f.exists()
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True, help="New directory for this pair")
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--trace", action="store_true")
    args = parser.parse_args()
    config = Path("g1/config.json")
    expected = json.loads(config.read_text())["model_files_sha256"]
    hashes = {name: digest(args.model / name) for name in expected}
    if hashes != expected:
        raise RuntimeError("model assets differ from the pinned revision")
    args.out.mkdir(parents=True, exist_ok=False)
    env_settings = {
        "CUDA_VISIBLE_DEVICES": "0",
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONNOUSERSITE": "1",
        "HF_HUB_OFFLINE": "1",
        "TOKENIZERS_PARALLELISM": "false",
        "HF_HOME": str(Path(".cache/huggingface").resolve()),
        "XDG_CACHE_HOME": str(Path(".cache").resolve()),
        "CUDA_CACHE_PATH": str(Path(".cache/cuda").resolve()),
        "TMPDIR": str(Path(".cache/tmp").resolve()),
    }
    for key in ("HF_HOME", "XDG_CACHE_HOME", "CUDA_CACHE_PATH", "TMPDIR"):
        Path(env_settings[key]).mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, **env_settings)
    src = {
        str(p): digest(p)
        for p in [config, Path("g1/probe.py"), Path("g1/audit.py"), Path(__file__)]
    }
    meta = {
        "started": datetime.now().astimezone().isoformat(),
        "cwd": os.getcwd(),
        "argv": sys.argv,
        "environment": env_settings,
        "code_sha256": src,
        "model_sha256": hashes,
        "paths": {},
    }
    journal = args.out / "launch.json"

    def save():
        journal.write_text(json.dumps(meta, indent=2) + "\n")

    save()
    failures = 0
    smi = shutil.which("nvidia-smi") or "/usr/lib/wsl/lib/nvidia-smi"
    fields = "timestamp,index,memory.used,memory.total,temperature.gpu,clocks.current.sm,clocks.current.memory,pstate,power.draw,utilization.gpu"
    telemetry = [smi, "--query-gpu=" + fields, "--format=csv,nounits", "-lms", "200"]
    for mode in ("bf16", "hqq4"):
        out = args.out / mode
        out.mkdir()
        cmd = [
            sys.executable,
            "-B",
            "-u",
            "g1/probe.py",
            "--mode",
            mode,
            "--config",
            str(config),
            "--model",
            str(args.model),
            "--out",
            str(out),
        ]
        if args.trace:
            cmd.append("--trace")
        entry = {"probe": cmd, "nvidia_smi": telemetry, "power_start": power()}
        meta["paths"][mode] = entry
        save()
        if entry["power_start"].get("AC1/online") != "1":
            raise RuntimeError("G1 fixes AC power for both paths")
        print("starting", mode, flush=True)
        with (out / "nvidia-smi.csv").open("x") as sensors, (out / "console.log").open("x") as log:
            monitor = subprocess.Popen(telemetry, stdout=sensors, stderr=subprocess.STDOUT, env=env)
            try:
                proc = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, env=env)
                entry["exit"] = proc.returncode
                failures += int(proc.returncode != 0)
            finally:
                monitor.terminate()
                monitor.wait()
        entry["power_end"] = power()
        save()
        print(mode, "exit", entry["exit"], (out / "console.log").read_text()[-750:], flush=True)
    return int(failures > 0)


if __name__ == "__main__":
    sys.exit(main())

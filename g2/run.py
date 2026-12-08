import argparse
from datetime import datetime, timezone
import hashlib
import importlib.metadata as md
import json
import shutil
from pathlib import Path
import subprocess
import sys
import time

import torch

from common import MODEL_DIR as MODEL, MODES, RUN_ROOT as ROOT, write_json
from engine import Service

SMI = shutil.which("nvidia-smi") or "/usr/lib/wsl/lib/nvidia-smi"


def hashfile(p):
    h = hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(b)
    return h.hexdigest()


def power():
    return Path("/sys/class/power_supply/AC1/online").read_text().strip()


def scheme():
    return (
        subprocess.check_output(["powercfg.exe", "/getactivescheme"])
        .decode("gb18030", errors="replace")
        .strip()
    )


def temp():
    return int(
        subprocess.check_output(
            [SMI, "--query-gpu=temperature.gpu", "--format=csv,noheader,nounits"], text=True
        ).strip()
    )


def admission(cfg):
    start = time.monotonic()
    while True:
        ac, t = power(), temp()
        if ac == "1" and cfg["temperature_C"][0] <= t <= cfg["temperature_C"][1]:
            return {"ac": ac, "temperature_C": t}
        if time.monotonic() - start > 120:
            raise RuntimeError(f"AC/temperature outside frozen range: {ac}, {t}")
        time.sleep(2)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("phase", choices=["dev", "formal"])
    p.add_argument("out", type=Path)
    p.add_argument(
        "--only-block", help="Recovery replay of a single contaminated block in a fresh process"
    )
    args = p.parse_args()
    cfgpath = Path("g2/design.json") if args.phase == "dev" else ROOT / "frozen.json"
    cfg = json.loads(cfgpath.read_text())
    if args.phase == "dev":
        candidates = json.loads((ROOT / "dev-design/calibration.json").read_text())
        cfg["top_k"] = min(
            candidates, key=lambda c: (-c["retained"], c["input_token_sum"], c["top_k"])
        )["top_k"]
    design = ROOT / (args.phase + "-design")
    if args.phase == "formal":
        freeze = json.loads((ROOT / "formal-seal.json").read_text())
        for fname, expected in freeze.items():
            # Only the offline scorer reads gold. Its file is verified before/after the service externally.
            if fname.endswith("/gold.jsonl"):
                continue
            if hashfile(Path(fname)) != expected:
                raise RuntimeError("formal seal mismatch " + fname)
    raw = {v["id"]: v for v in map(json.loads, (design / "public.jsonl").read_text().splitlines())}
    blocks = json.loads((design / "schedule.json").read_text())
    g1 = json.loads(Path("g1/config.json").read_text())
    assert all(hashfile(MODEL / n) == h for n, h in g1["model_files_sha256"].items())
    versions = {n: md.version(n) for n in ("torch", "transformers", "hqq", "wonderwords")}
    assert all(versions[n] == g1[n] for n in ("torch", "transformers", "hqq"))
    if args.only_block and not any(block["qid"] == args.only_block for block in blocks):
        p.error(f"Unknown document: {args.only_block}")
    args.out.mkdir(parents=True, exist_ok=False)
    journal = {
        "argv": sys.argv,
        "phase": args.phase,
        "config": cfg,
        "versions": versions,
        "gpu": torch.cuda.get_device_name(),
        "model": g1["model"],
        "revision": g1["revision"],
        "model_assets_verified": True,
        "code_sha256": {str(f): hashfile(f) for f in Path("g2").glob("*.py")},
        "power_scheme_start": scheme(),
        "wall_utc": datetime.now(timezone.utc).isoformat(),
        "time_clock": str(time.get_clock_info("monotonic")),
    }
    assert "381b4222-f694-41f0-9685-ff5bb260df2e" in journal["power_scheme_start"]
    write_json(args.out / "session.json", journal)
    fields = "timestamp,index,memory.used,memory.total,temperature.gpu,clocks.current.sm,clocks.current.memory,pstate,power.draw,utilization.gpu"
    with (args.out / "nvidia-smi.csv").open("x") as log:
        mon = subprocess.Popen(
            [SMI, "--query-gpu=" + fields, "--format=csv,nounits", "-lms", "200"],
            stdout=log,
            stderr=subprocess.STDOUT,
        )
        try:
            load = time.monotonic_ns()
            srv = Service(MODEL, cfg, g1)
            torch.cuda.synchronize()
            load = time.monotonic_ns() - load
            warm = {
                "id": "warmup-synthetic",
                "document": "One of the special magic numbers for silver-lamp is: 1234567.",
                "query": "What is the special magic number for silver-lamp?",
            }
            warmrows = []
            for mode in MODES:
                warmrows.append(srv.request(warm, mode, cfg["common_cap"]))
            write_json(args.out / "warmup.json", {"model_load_ns": load, "requests": warmrows})
            base = warmrows[-1]["post_allocated"]
            assert warmrows[-1]["cleanup_ok"] and all(x["status"] == "complete" for x in warmrows)
            if args.phase == "dev":
                controls = []
                for mode in ("full_bf16", "full_hqq4"):
                    res = srv.request(warm, mode, cfg["common_cap"], control_hold=True)
                    controls.append(res)
                write_json(args.out / "timeout-controls.json", controls)
                assert all(
                    x["status"] == "timeout" and x["cleanup_ok"] and x["held_active_bytes"] > base
                    for x in controls
                )
            count = 0
            for j, block in enumerate(blocks):
                if args.only_block and block["qid"] != args.only_block:
                    continue
                for k, mode in enumerate(block["modes"]):
                    initial = admission(cfg)
                    row = srv.request(raw[block["qid"]], mode, block["cap"])
                    row.update(
                        block=j, slot=k, admission=initial, ac_end=power(), expected_baseline=base
                    )
                    row["block_clean"] = (
                        row["cleanup_ok"]
                        and row["baseline_allocated"] == base
                        and row["ac_end"] == "1"
                    )
                    write_json(args.out / f"{j:03d}-{k}-{mode}.json", row)
                    if not row["block_clean"] or row["status"] == "runtime_error":
                        raise RuntimeError(
                            f"block stopped: {j}/{mode} {row.get('error', 'cleanup/power')}"
                        )
                    count += 1
                print(f"block {j + 1}/{len(blocks)} complete", flush=True)
            srv.pool.shutdown()
            end_scheme = scheme()
            write_json(
                args.out / "end.json",
                {
                    "requests": count,
                    "active_requests": len(srv.active),
                    "final_allocated": torch.cuda.memory_allocated(),
                    "baseline": base,
                    "power_scheme": end_scheme,
                },
            )
            assert end_scheme == journal["power_scheme_start"]
            if args.phase == "formal":
                journals = [args.out / "warmup.json", *sorted(args.out.glob("[0-9]*.json"))]
                offset = datetime.now().astimezone().utcoffset()
                write_json(
                    args.out / "write-clock.json",
                    {
                        "clock": "File modification times in execution order, Unix epoch nanoseconds",
                        "utc_offset_minutes": int(offset.total_seconds() / 60),
                        "mtime_ns": {path.name: path.stat().st_mtime_ns for path in journals},
                    },
                )
        finally:
            mon.terminate()
            mon.wait()


if __name__ == "__main__":
    main()

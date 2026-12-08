"""Align sampled card telemetry to the formal request blocks using preserved wall times of consecutive journal writes."""

import csv
from datetime import datetime, timezone, timedelta
import json
from pathlib import Path

from common import RUN_ROOT as R


def blocks(path):
    run = R / "formal-01"
    clock_path = R / "formal-write-clock.json"
    if not clock_path.exists():
        clock_path = run / "write-clock.json"
    clock = json.loads(clock_path.read_text())
    written = clock["mtime_ns"]
    previous = written["warmup.json"]
    with (run / "nvidia-smi.csv").open() as f:
        samples = list(csv.DictReader(f, skipinitialspace=True))
    tz = timezone(timedelta(minutes=clock.get("utc_offset_minutes", 480)))
    for s in samples:
        wall = datetime.strptime(s["timestamp"], "%Y/%m/%d %H:%M:%S.%f").replace(tzinfo=tz)
        s["wall_ns"] = int(wall.timestamp()) * 1_000_000_000 + wall.microsecond * 1000
    schedule = json.loads((R / "formal-design/schedule.json").read_text())
    rows = []
    for j, b in enumerate(schedule):
        files = sorted(run.glob(f"{j:03d}-*.json"))
        reqs = [json.loads(p.read_text()) for p in files]
        assert len(reqs) == 4
        times = [previous] + [written[p.name] for p in files]
        gaps = [b - a for a, b in zip(times, times[1:])]
        assert min(gaps) > 0
        pts = [s for s in samples if previous < s["wall_ns"] <= times[-1]]
        previous = times[-1]

        def vals(key):
            return [
                float(s[key])
                for s in pts
                if s[key].strip() not in ("[N/A]", "N/A", "[Not Supported]")
            ]

        temp = vals("temperature.gpu")
        clocks = vals("clocks.current.sm [MHz]")
        watts = vals("power.draw [W]")
        mem = vals("memory.used [MiB]")
        rows.append(
            {
                "block": j,
                "qid": b["qid"],
                "ac_all": all(x["ac_end"] == x["admission"]["ac"] == "1" for x in reqs),
                "start_min_C": min(x["admission"]["temperature_C"] for x in reqs),
                "start_max_C": max(x["admission"]["temperature_C"] for x in reqs),
                "max_request_envelope_ms": max(gaps) / 1e6,
                "samples": len(pts),
                "sample_min_C": min(temp, default=None),
                "sample_max_C": max(temp, default=None),
                "sm_MHz_min_raw": min(clocks, default=None),
                "sm_MHz_max_raw": max(clocks, default=None),
                "power_W_max_raw": max(watts, default=None),
                "device_MiB_max_sample": max(mem, default=None),
                "allocator_MiB_peak": max(x["peak_allocated"] for x in reqs) / 2**20,
                "all_expected_cache_classes": all(
                    x["actual_layer_class"]
                    == ("DynamicLayer" if x["mode"].endswith("bf16") else "HQQQuantizedLayer")
                    for x in reqs
                ),
            }
        )
    with path.open("x", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    return rows


if __name__ == "__main__":
    import sys

    blocks(Path(sys.argv[1]))

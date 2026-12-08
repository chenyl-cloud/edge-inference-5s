"""Freeze parameters after all development requests and before generating formal documents."""

import datetime
import hashlib
import json
from pathlib import Path
from common import RUN_ROOT as ROOT, write_json


def main():
    cfg = json.loads(Path("g2/design.json").read_text())
    dev = ROOT / "dev-01"
    schedule = json.loads((ROOT / "dev-design/schedule.json").read_text())
    gold = {
        r["id"]: r
        for r in map(json.loads, (ROOT / "dev-design/gold.jsonl").read_text().splitlines())
    }
    checks = json.loads((dev / "end.json").read_text())
    assert checks["requests"] == 4 * len(schedule) and checks["active_requests"] == 0
    assert checks["final_allocated"] == checks["baseline"]
    summary = []
    capacity = {}
    for j, block in enumerate(schedule):
        for k, mode in enumerate(block["modes"]):
            x = json.loads((dev / f"{j:03d}-{k}-{mode}.json").read_text())
            g = gold[x["qid"]]
            assert x["qid"] == block["qid"] and x["mode"] == mode and x["block_clean"]
            row = {
                "qid": x["qid"],
                "size": g["target"],
                "mode": mode,
                "cap": x["cap"],
                "input": x["input_tokens"],
                "forward_finished": "prefill_end" in x["marks"],
                "status": x["status"],
                "success": x["status"] == "complete" and x["parsed"] == g["answer"],
                "censored": x["right_censored"],
                "wall_ms": (x["client_observed"] - x["start"]) / 1e6,
                "peak_bytes": x["peak_allocated"],
            }
            summary.append(row)
            if g["split"] == "capacity":
                capacity.setdefault(g["target"], {})[mode] = row
    cal = json.loads((ROOT / "dev-design/calibration.json").read_text())
    cfg["top_k"] = min(cal, key=lambda c: (-c["retained"], c["input_token_sum"], c["top_k"]))[
        "top_k"
    ]
    cfg["low_only_candidates"] = [
        n
        for n, m in capacity.items()
        if m["full_bf16"]["status"] == "oom" and m["full_hqq4"]["status"] == "complete"
    ]
    assert not (ROOT / "formal-design").exists()
    write_json(ROOT / "dev-summary.json", summary)
    cfg["predeclared_representative"] = "formal_a-4096-middle-0"
    cfg["frozen_at_utc"] = datetime.datetime.now(datetime.timezone.utc).isoformat()
    cfg["threshold_definition"] = (
        "4096 common deployment limit for main and policy-stress arms; measured extension only where actual BF16 OOM and HQQ full prompt completes by 5 seconds"
    )
    cfg["dev_summary_sha256"] = hashlib.sha256((ROOT / "dev-summary.json").read_bytes()).hexdigest()
    write_json(ROOT / "frozen.json", cfg)
    print("Selected top_k", cfg["top_k"], "extension candidates", cfg["low_only_candidates"])
    for size, modes in sorted(capacity.items()):
        print(
            size,
            [
                (m, x["input"], x["status"], round(x["wall_ms"]), x["forward_finished"])
                for m, x in modes.items()
            ],
        )


if __name__ == "__main__":
    main()

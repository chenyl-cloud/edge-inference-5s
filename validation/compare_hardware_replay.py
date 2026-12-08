#!/usr/bin/env python3
"""Compare a hardware replay with the primary measurements."""

import gzip
import json
from pathlib import Path
import argparse

REPO = Path(__file__).resolve().parents[1]
SEALED = REPO / "runs/G1-20261208"
MIB = 1024 * 1024


def load_json(p: Path):
    return json.loads(p.read_text(encoding="utf-8"))


def summarize_cache(p: Path):
    layers = load_json(p)
    seen = {}
    bad = 0
    for row in layers:
        for tname, t in row["tensors"].items():
            if t["device"] != "cuda:0":
                bad += 1
            if t["storage_bytes"] > 0:
                if (t.get("cuda_memory_type"), t.get("is_managed"), t.get("device_ordinal")) != (
                    2,
                    0,
                    0,
                ):
                    bad += 1
                seen[t["storage_ptr"]] = (
                    tname.split(".", 1)[1] if "." in tname else "dense_or_residual",
                    t["storage_bytes"],
                )
    comps = {}
    for k, v in seen.values():
        comps[k] = comps.get(k, 0) + v
    return {
        "bytes": sum(comps.values()),
        "components": comps,
        "live_allocs": len(seen),
        "bad_cuda": bad,
    }


def summarize_dispatch(p: Path):
    rows = 0
    non_cuda = 0
    sdpa = 0
    pack = 0
    unpack = 0
    nonzero = 0
    with gzip.open(p, "rt", encoding="utf-8") as f:
        for line in f:
            rows += 1
            r = json.loads(line)
            if any(t[0] != "cuda:0" for t in r["in"] + r["out"]):
                non_cuda += 1
            op, reg = r["op"], r["region"]
            if reg == "attention" and op == "aten.scaled_dot_product_attention.default":
                sdpa += 1
            elif reg == "quantize" and op == "aten.__lshift__.Scalar":
                pack += 1
            elif reg == "dequantize" and op == "aten.__rshift__.Scalar":
                unpack += 1
            elif op == "aten.is_nonzero.default":
                nonzero += 1
    return {
        "rows": rows,
        "non_cuda": non_cuda,
        "sdpa": sdpa,
        "pack": pack,
        "unpack": unpack,
        "is_nonzero": nonzero,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="New JSON result file")
    parser.add_argument(
        "--replay-root", type=Path, default=REPO / "validation/records/hardware-replay"
    )
    args = parser.parse_args()
    out = {}
    for s_pair, r_pair, traced in [
        ("plain-01", "replay-plain", False),
        ("trace-01", "replay-trace", True),
    ]:
        out[s_pair] = {}
        for mode in ("bf16", "hqq4"):
            sd = SEALED / s_pair / mode
            rd = args.replay_root / r_pair / mode
            s_res, r_res = load_json(sd / "result.json"), load_json(rd / "result.json")
            s_pre, r_pre = (
                summarize_cache(sd / "prefill-cache.json"),
                summarize_cache(rd / "prefill-cache.json"),
            )
            s_bnd, r_bnd = (
                summarize_cache(sd / "boundary-cache.json"),
                summarize_cache(rd / "boundary-cache.json"),
            )
            rec = {
                "input_sha256_match": s_res["model_input_sha256"] == r_res["model_input_sha256"],
                "output_ids_match": s_res["output_ids"] == r_res["output_ids"],
                "output_ids": r_res["output_ids"],
                "prefill_cache_exact_match": s_pre == r_pre,
                "boundary_cache_exact_match": s_bnd == r_bnd,
                "boundary_bytes": r_bnd["bytes"],
                "replay_bad_cuda": r_pre["bad_cuda"] + r_bnd["bad_cuda"],
                "peak_allocated_sealed_bytes": s_res["allocator_at_completion"]["peak_allocated"],
                "peak_allocated_replay_bytes": r_res["allocator_at_completion"]["peak_allocated"],
                "peak_allocated_exact_match": (
                    s_res["allocator_at_completion"]["peak_allocated"]
                    == r_res["allocator_at_completion"]["peak_allocated"]
                ),
                "peak_reserved_sealed_bytes": s_res["allocator_at_completion"]["peak_reserved"],
                "peak_reserved_replay_bytes": r_res["allocator_at_completion"]["peak_reserved"],
                "peak_reserved_exact_match": (
                    s_res["allocator_at_completion"]["peak_reserved"]
                    == r_res["allocator_at_completion"]["peak_reserved"]
                ),
                "replay_step_wall_ms": {
                    s["phase"]: round((s["end_unix_ns"] - s["start_unix_ns"]) / 1e6, 3)
                    for s in r_res["steps"]
                },
            }
            if traced:
                s_disp = summarize_dispatch(sd / "dispatch.jsonl.gz")
                r_disp = summarize_dispatch(rd / "dispatch.jsonl.gz")
                s_ev = load_json(sd / "cuda-events.json")
                r_ev = load_json(rd / "cuda-events.json")
                rec["dispatch_sealed"] = s_disp
                rec["dispatch_replay"] = r_disp
                rec["dispatch_core_match"] = (
                    s_disp["non_cuda"] == r_disp["non_cuda"] == 0
                    and s_disp["sdpa"] == r_disp["sdpa"]
                    and s_disp["pack"] == r_disp["pack"]
                    and s_disp["unpack"] == r_disp["unpack"]
                )
                rec["cuda_events_count_match"] = len(s_ev) == len(r_ev)
                rec["cuda_events_all_positive"] = all(e["cuda_event_ms"] > 0 for e in r_ev)
            out[s_pair][mode] = rec

    with args.out.open("x", encoding="utf-8") as output:
        output.write(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()

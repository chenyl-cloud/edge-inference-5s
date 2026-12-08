#!/usr/bin/env python3
"""Independently verify GPU cache evidence and backend asset fingerprints."""

from collections import Counter, defaultdict
import csv
import gzip
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import argparse
import os

REPO = Path(__file__).resolve().parents[1]
RUN = REPO / "runs/G1-20261208"
MIB = 1024 * 1024


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def audit_model_and_backend():
    ms = load_json(RUN / "model-sources.json")
    cfg = load_json(REPO / "g1/config.json")
    mdir = Path(os.environ.get("EDGE_MODEL_DIR", REPO / ".cache/model")).resolve()
    model_results = {}
    for item in ms["verified_files"]:
        p = mdir / item["name"]
        actual = sha256_file(p)
        sz = p.stat().st_size
        model_results[item["name"]] = {
            "exists": p.exists(),
            "bytes": sz,
            "bytes_match": sz == item["bytes"],
            "sha256_match_sources": actual == item["sha256"],
            "sha256_match_config": actual == cfg["model_files_sha256"][item["name"]],
        }

    bb = load_json(RUN / "backend-build.json")
    backend_results = {}
    for pkg, info in bb.items():
        spec = importlib.util.find_spec(pkg)
        root = Path(spec.origin).parent.parent
        backend_results[pkg] = {}
        for rel, exp in info["source_sha256"].items():
            p = root / rel
            actual = sha256_file(p)
            backend_results[pkg][rel] = {
                "path": str(Path("site-packages") / rel),
                "sha256_match": actual == exp,
            }
    return {
        "model_dir": ".cache/model",
        "model_files": model_results,
        "backend_sources": backend_results,
    }


def audit_residency(path: Path):
    data = load_json(path)
    params = data["parameters"]
    buffers = data["buffers"]
    param_dtypes = Counter(v["dtype"] for v in params.values())
    param_devices = Counter(v["device"] for v in params.values())
    buffer_details = {
        k: {
            kk: v[kk]
            for kk in (
                "dtype",
                "device",
                "shape",
                "storage_bytes",
                "cuda_memory_type",
                "is_managed",
                "device_ordinal",
            )
            if kk in v
        }
        for k, v in buffers.items()
    }
    bad_cuda = []
    param_ptrs = {}
    for group_name, group in (("parameters", params), ("buffers", buffers)):
        for k, v in group.items():
            if v["device"] != "cuda:0":
                bad_cuda.append((group_name, k, "device", v["device"]))
            if v["storage_bytes"] > 0:
                attrs = (v.get("cuda_memory_type"), v.get("is_managed"), v.get("device_ordinal"))
                if attrs != (2, 0, 0):
                    bad_cuda.append((group_name, k, "attrs", attrs))
                param_ptrs[v["storage_ptr"]] = v["storage_bytes"]
    return {
        "num_params": len(params),
        "num_buffers": len(buffers),
        "param_dtypes": dict(param_dtypes),
        "param_devices": dict(param_devices),
        "buffer_details": buffer_details,
        "unique_model_storage_bytes": sum(param_ptrs.values()),
        "bad_cuda": bad_cuda,
    }


def audit_cache_snapshot(path: Path, mode: str, expected_tokens: int):
    layers = load_json(path)
    assert len(layers) == 28
    assert [x["layer"] for x in layers] == list(range(28))
    ptr_map = {}
    duplicate_ptrs = []
    bad_cuda = []
    comp_bytes = Counter()
    comp_counts = Counter()
    empty_tensors = []
    formats_seen = set()

    for row in layers:
        assert row["tokens"] == expected_tokens
        for tname, t in row["tensors"].items():
            if t["device"] != "cuda:0":
                bad_cuda.append((row["layer"], tname, "device", t["device"]))
            sb = t["storage_bytes"]
            if sb == 0:
                empty_tensors.append((row["layer"], tname, t["shape"], t["dtype"]))
            else:
                attrs = (t.get("cuda_memory_type"), t.get("is_managed"), t.get("device_ordinal"))
                if attrs != (2, 0, 0):
                    bad_cuda.append((row["layer"], tname, "attrs", attrs))
                ptr = t["storage_ptr"]
                if ptr in ptr_map:
                    duplicate_ptrs.append((row["layer"], tname, ptr, ptr_map[ptr]))
                else:
                    ptr_map[ptr] = (row["layer"], tname, sb)
                comp = tname.split(".", 1)[1] if "." in tname else "dense_or_residual"
                comp_bytes[comp] += sb
                comp_counts[comp] += 1
        if mode == "hqq4":
            for role in ("keys", "values"):
                fm = row["format"][role]
                formats_seen.add(
                    (
                        role,
                        fm["packing"],
                        fm["nbits"],
                        fm["axis"],
                        fm["group_size"],
                        fm["compute_dtype"],
                        tuple(fm["shape"]),
                    )
                )

    return {
        "layers": len(layers),
        "tokens": expected_tokens,
        "total_bytes": sum(comp_bytes.values()),
        "total_MiB": round(sum(comp_bytes.values()) / MIB, 4),
        "components_bytes": dict(comp_bytes),
        "components_counts": dict(comp_counts),
        "empty_tensors_count": len(empty_tensors),
        "sample_empty_tensor": empty_tensors[0] if empty_tensors else None,
        "duplicate_ptrs": duplicate_ptrs,
        "bad_cuda": bad_cuda,
        "unique_formats": [list(x) for x in sorted(formats_seen)],
    }


def audit_dispatch(path: Path, mode: str):
    op_counts = Counter()
    region_counts = Counter()
    region_op_counts = Counter()
    non_cuda = []
    cpu_or_copy_ops = Counter()
    sdpa_ops = Counter()
    sdpa_details = defaultdict(list)
    pack_by_phase_layer = Counter()
    unpack_by_phase_layer = Counter()
    cat_by_phase_layer = Counter()
    is_nonzero_contexts = Counter()

    with gzip.open(path, "rt", encoding="utf-8") as f:
        total_rows = 0
        for line in f:
            total_rows += 1
            r = json.loads(line)
            op = r["op"]
            reg = r["region"]
            ph = r["phase"]
            ly = r["layer"]
            op_counts[op] += 1
            region_counts[reg] += 1
            region_op_counts[(reg, op)] += 1

            for side, tlist in (("in", r["in"]), ("out", r["out"])):
                for t in tlist:
                    if t[0] != "cuda:0":
                        non_cuda.append((total_rows, ph, ly, reg, op, side, t))

            if any(
                k in op.lower()
                for k in (
                    "copy",
                    "to",
                    "cpu",
                    "host",
                    "item",
                    "local_scalar",
                    "nonzero",
                    "flash",
                    "sdpa",
                    "scaled_dot",
                )
            ):
                cpu_or_copy_ops[(reg, op)] += 1

            if "scaled_dot_product" in op or "flash_attention" in op:
                sdpa_ops[(reg, op)] += 1
                sdpa_details[(ph, op)].append((ly, r["in"][:3], r["out"][:1]))

            if reg == "quantize" and op == "aten.__lshift__.Scalar":
                pack_by_phase_layer[(ph, ly)] += 1
            if reg == "dequantize" and op == "aten.__rshift__.Scalar":
                unpack_by_phase_layer[(ph, ly)] += 1
            if reg == "cache" and op == "aten.cat.default":
                cat_by_phase_layer[(ph, ly)] += 1
            if op == "aten.is_nonzero.default":
                t0 = r["in"][0] if r["in"] else None
                sig = (t0[0], t0[1], tuple(t0[2])) if t0 else ()
                is_nonzero_contexts[(ph, reg, sig)] += 1

    # Inspect all distinct ops in quantize and dequantize regions
    q_ops = {op: c for (reg, op), c in region_op_counts.items() if reg == "quantize"}
    dq_ops = {op: c for (reg, op), c in region_op_counts.items() if reg == "dequantize"}
    cache_ops = {op: c for (reg, op), c in region_op_counts.items() if reg == "cache"}

    return {
        "total_rows": total_rows,
        "unique_ops_count": len(op_counts),
        "region_counts": dict(region_counts),
        "non_cuda_count": len(non_cuda),
        "non_cuda_sample": non_cuda[:5],
        "special_ops": {f"{r}:{o}": c for (r, o), c in sorted(cpu_or_copy_ops.items())},
        "sdpa_ops": {f"{r}:{o}": c for (r, o), c in sorted(sdpa_ops.items())},
        "pack_phases": dict(Counter(ph for ph, _ in pack_by_phase_layer.elements())),
        "unpack_phases": dict(Counter(ph for ph, _ in unpack_by_phase_layer.elements())),
        "cat_phases": dict(Counter(ph for ph, _ in cat_by_phase_layer.elements())),
        "is_nonzero_contexts": {str(k): v for k, v in is_nonzero_contexts.items()},
        "quantize_region_ops": dict(sorted(q_ops.items(), key=lambda x: -x[1])),
        "dequantize_region_ops": dict(sorted(dq_ops.items(), key=lambda x: -x[1])),
        "cache_region_ops": dict(sorted(cache_ops.items(), key=lambda x: -x[1])),
    }


def audit_cuda_events(path: Path):
    rows = load_json(path)
    by_phase_region = defaultdict(list)
    non_pos = []
    for r in rows:
        ms = r["cuda_event_ms"]
        if not (isinstance(ms, (int, float)) and math.isfinite(ms) and ms > 0):
            non_pos.append(r)
        by_phase_region[(r["phase"], r["region"])].append(ms)
    summary = {}
    for (ph, reg), vals in sorted(by_phase_region.items()):
        summary[f"{ph}/{reg}"] = {
            "count": len(vals),
            "sum_ms": round(sum(vals), 3),
            "min_ms": round(min(vals), 4),
            "max_ms": round(max(vals), 4),
        }
    return {"total_events": len(rows), "non_positive_events": non_pos, "summary": summary}


def audit_telemetry(path: Path):
    with path.open("r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f, skipinitialspace=True))
    sm_clocks = [int(r["clocks.current.sm [MHz]"]) for r in rows]
    powers = [float(r["power.draw [W]"]) for r in rows]
    temps = [int(r["temperature.gpu"]) for r in rows]
    mems = [int(r["memory.used [MiB]"]) for r in rows]
    anomalies = [
        {
            "ts": r["timestamp"],
            "sm_MHz": int(r["clocks.current.sm [MHz]"]),
            "power_W": float(r["power.draw [W]"]),
            "pstate": r["pstate"],
            "mem_MiB": int(r["memory.used [MiB]"]),
        }
        for r in rows
        if int(r["clocks.current.sm [MHz]"]) > 3500 or float(r["power.draw [W]"]) > 110.0
    ]
    return {
        "samples": len(rows),
        "mem_peak_MiB": max(mems),
        "temp_range_C": [min(temps), max(temps)],
        "sm_clock_range_MHz": [min(sm_clocks), max(sm_clocks)],
        "power_range_W": [min(powers), max(powers)],
        "anomalies": anomalies,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="New JSON result file")
    args = parser.parse_args()
    report = {
        "model_and_backend": audit_model_and_backend(),
        "runs": {},
    }
    for pair in ("plain-01", "trace-01"):
        report["runs"][pair] = {}
        for mode in ("bf16", "hqq4"):
            d = RUN / pair / mode
            res = load_json(d / "result.json")
            setup = load_json(d / "setup.json")
            step_ms = {
                s["phase"]: round((s["end_unix_ns"] - s["start_unix_ns"]) / 1e6, 3)
                for s in res["steps"]
            }
            entry = {
                "configured_context": setup["configured_context"],
                "original_model_context": setup["original_model_context"],
                "cache_class": setup["cache_class"],
                "cache_offloading": setup["cache_offloading"],
                "output_ids": res["output_ids"],
                "output_text": res["output_text"],
                "step_wall_ms": step_ms,
                "total_steps_wall_ms": round(sum(step_ms.values()), 3),
                "peak_allocated_MiB": round(
                    res["allocator_at_completion"]["peak_allocated"] / MIB, 4
                ),
                "peak_reserved_MiB": round(
                    res["allocator_at_completion"]["peak_reserved"] / MIB, 4
                ),
                "final_allocated_MiB": round(res["allocator_at_completion"]["allocated"] / MIB, 4),
                "residency": audit_residency(d / "model-residency.json"),
                "prefill_cache": audit_cache_snapshot(d / "prefill-cache.json", mode, 4092),
                "boundary_cache": audit_cache_snapshot(d / "boundary-cache.json", mode, 4096),
                "telemetry": audit_telemetry(d / "nvidia-smi.csv"),
            }
            if pair == "trace-01":
                entry["dispatch"] = audit_dispatch(d / "dispatch.jsonl.gz", mode)
                entry["cuda_events"] = audit_cuda_events(d / "cuda-events.json")
            report["runs"][pair][mode] = entry

    # Exact KV reduction calculation
    bf_b = report["runs"]["plain-01"]["bf16"]["boundary_cache"]["total_bytes"]
    hq_b = report["runs"]["plain-01"]["hqq4"]["boundary_cache"]["total_bytes"]
    report["kv_reduction_ratio"] = round((bf_b - hq_b) / bf_b, 6)
    report["kv_reduction_pct"] = round(100.0 * (bf_b - hq_b) / bf_b, 4)

    with args.out.open("x", encoding="utf-8") as output:
        output.write(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    print(
        json.dumps(
            {
                "kv_reduction_pct": report["kv_reduction_pct"],
                "model_files_all_ok": all(
                    all(v.values()) for v in report["model_and_backend"]["model_files"].values()
                ),
                "backend_sources_all_ok": all(
                    all(x["sha256_match"] for x in pkg.values())
                    for pkg in report["model_and_backend"]["backend_sources"].values()
                ),
                "bf16_dispatch_sdpa": report["runs"]["trace-01"]["bf16"]["dispatch"]["sdpa_ops"],
                "hqq4_dispatch_sdpa": report["runs"]["trace-01"]["hqq4"]["dispatch"]["sdpa_ops"],
                "bf16_special_ops": report["runs"]["trace-01"]["bf16"]["dispatch"]["special_ops"],
                "hqq4_special_ops": report["runs"]["trace-01"]["hqq4"]["dispatch"]["special_ops"],
                "bf16_non_cuda": report["runs"]["trace-01"]["bf16"]["dispatch"]["non_cuda_count"],
                "hqq4_non_cuda": report["runs"]["trace-01"]["hqq4"]["dispatch"]["non_cuda_count"],
                "plain_bf16_step_ms": report["runs"]["plain-01"]["bf16"]["step_wall_ms"],
                "plain_hqq4_step_ms": report["runs"]["plain-01"]["hqq4"]["step_wall_ms"],
            },
            indent=2,
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()

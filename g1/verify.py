"""Recompute G1 evidence from raw files with the Python standard library; writes only stdout."""

import argparse
from collections import Counter, defaultdict
import csv
import gzip
import hashlib
import json
import math
from pathlib import Path


def read(path):
    return json.loads(path.read_text())


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def cuda_allocation(tensor):
    require(tensor["device"] == "cuda:0", f"non-CUDA tensor: {tensor}")
    if tensor["storage_bytes"]:
        require(
            (tensor["cuda_memory_type"], tensor["is_managed"], tensor["device_ordinal"])
            == (2, 0, 0),
            f"allocation is not ordinary device-0 memory: {tensor}",
        )


def cache_bytes(records, mode, cfg, setup, tokens):
    n, heads, dim = (setup[k] for k in ("num_layers", "kv_heads", "head_dim"))
    prompt = cfg["context_cap"] - cfg["greedy_tokens"]
    stored = {}
    require([x["layer"] for x in records] == list(range(n)), "incomplete cache-layer inventory")
    for row in records:
        tensors = row["tensors"]
        require(row["tokens"] == tokens, "wrong cache length")
        require(
            row["class"] == {"bf16": "DynamicLayer", "hqq4": "HQQQuantizedLayer"}[mode],
            "cache class",
        )
        for role in ("keys", "values"):
            dense = tensors[role]
            require(dense["dtype"] == "torch.bfloat16", "dense or residual dtype")
            if mode == "bf16":
                require(dense["shape"] == [1, heads, tokens, dim], "dense KV shape")
            else:
                meta = row["format"][role]
                packed = tensors[role + ".packed"]
                spec = cfg["paths"]["hqq4"]
                require(
                    meta["packing"] == "4bit_u8"
                    and meta["nbits"] == spec["nbits"]
                    and meta["axis"] == spec["axis_key" if role == "keys" else "axis_value"]
                    and meta["group_size"] == spec["q_group_size"]
                    and meta["compute_dtype"] == "torch.bfloat16",
                    "HQQ format or parameters",
                )
                require(
                    meta["shape"] == [1, heads, prompt, dim]
                    and packed["dtype"] == "torch.uint8"
                    and packed["numel"] * 2 == math.prod(meta["shape"]),
                    "packed payload extent",
                )
                require(dense["numel"] == (tokens - prompt) * heads * dim, "BF16 residual extent")
                for suffix in ("scale", "zero"):
                    t = tensors[role + "." + suffix]
                    require(
                        t["dtype"] == "torch.bfloat16"
                        and t["numel"] * spec["q_group_size"] == math.prod(meta["shape"]),
                        "quantization metadata extent",
                    )
        for name, desc in tensors.items():
            cuda_allocation(desc)
            extent = desc["storage_bytes"]
            if extent:
                key = desc["storage_ptr"]
                require(key not in stored, "unexpected alias across KV stores")
                stored[key] = (name.partition(".")[2] or "dense_or_residual", extent)
    sizes = Counter()
    for kind, size in stored.values():
        sizes[kind] += size
    return {
        "bytes": sum(sizes.values()),
        "components": dict(sizes),
        "live_device_allocations": len(stored),
    }


def dispatch_evidence(out, mode, phases, setup, prompt):
    coverage = defaultdict(Counter)
    operations, scalar_checks = Counter(), Counter()
    n = setup["num_layers"]
    with gzip.open(out / "dispatch.jsonl.gz", "rt") as stream:
        for line in stream:
            row = json.loads(line)
            region, op, coord = row["region"], row["op"], (row["phase"], row["layer"])
            require(
                all(t[0] == "cuda:0" for t in row["in"] + row["out"]),
                f"observed non-CUDA tensor at {coord}/{region}/{op}",
            )
            operations[region] += 1
            if op == "aten.is_nonzero.default":
                require(math.prod(row["in"][0][2]) == 1, "non-scalar quantizer control")
                scalar_checks[region] += 1
            if region == "attention" and op == "aten.scaled_dot_product_attention.default":
                q, k, v = row["in"][:3]
                require(
                    all(t[1] == "torch.bfloat16" for t in [q, k, v, row["out"][0]]), "SDPA operands"
                )
                step = phases.index(coord[0])
                require(
                    k[2] == v[2] == [1, setup["kv_heads"], prompt + step, setup["head_dim"]]
                    and q[2][2] == (prompt if step == 0 else 1),
                    "SDPA length or extent",
                )
                coverage["attention"][coord] += 1
            elif region == "cache" and op == "aten.cat.default":
                coverage["cache_cat"][coord] += 1
            elif region == "quantize" and op == "aten.__lshift__.Scalar":
                coverage["pack"][coord] += 1
            elif region == "dequantize" and op == "aten.__rshift__.Scalar":
                require(row["in"][0][1] == "torch.uint8", "unpack input dtype")
                coverage["unpack"][coord] += 1
    for i in range(n):
        for step, phase in enumerate(phases):
            coord = phase, i
            require(coverage["attention"][coord] == 1, f"missing or repeated SDPA at {coord}")
            if mode == "bf16":
                require(coverage["cache_cat"][coord] == 2, f"dense K/V updates at {coord}")
            elif step == 0:
                require(coverage["pack"][coord] == 2, f"missing K/V packing at {coord}")
            else:
                require(coverage["unpack"][coord] == 2, f"missing K/V unpacking at {coord}")
    events = read(out / "cuda-events.json")
    measured = Counter(
        (e["phase"], e["layer"], e["region"]) for e in events if e["cuda_event_ms"] > 0
    )
    for i in range(n):
        for phase in phases:
            for region in ["attention", "cache"]:
                require(
                    measured[phase, i, region] == 1, f"missing device event: {phase}/{i}/{region}"
                )
            if mode == "hqq4":
                scope = "quantize" if phase == "prefill" else "dequantize"
                require(measured[phase, i, scope] == 2, f"missing K/V events: {phase}/{i}/{scope}")
    return {
        "op_rows": sum(operations.values()),
        "regions": dict(operations),
        "selected_ops": {name: sum(c.values()) for name, c in coverage.items()},
        "cuda_event_intervals": len(events),
        "observed_non_cuda_tensors": 0,
        "is_nonzero_scalar_checks": dict(scalar_checks),
    }


def survey(out, mode, cfg, traced):
    cap = cfg["context_cap"]
    budget = cfg["greedy_tokens"]
    prompt = cap - budget
    setup, result = read(out / "setup.json"), read(out / "result.json")
    require(
        setup["configured_context"] == cap
        and setup["revision"] == cfg["revision"]
        and setup["batch"] == 1
        and setup["device_map"] == {"": "cuda:0"}
        and setup["cache_offloading"] is False
        and setup["sdpa_backends_allowed"] == ["FLASH_ATTENTION"]
        and setup["request"] == cfg["paths"][mode]
        and setup["trace"] == traced,
        f"{out}: actual deployment or cache settings",
    )
    require(
        all(setup["versions"][k] == cfg[k] for k in ("hqq", "torch", "transformers")),
        "backend versions",
    )
    weights = read(out / "model-residency.json")
    for group in weights.values():
        for t in group.values():
            cuda_allocation(t)
    require(
        all(t["dtype"] == "torch.bfloat16" for t in weights["parameters"].values()), "weight dtype"
    )
    for i in range(setup["num_layers"]):
        for name in ("q_proj", "k_proj", "v_proj", "o_proj"):
            require(
                f"model.layers.{i}.self_attn.{name}.weight" in weights["parameters"],
                "missing weight",
            )
    request = read(out / "input.json")
    unit = request["unit"]
    require(
        request["prompt_ids"] == (unit * ((prompt + len(unit) - 1) // len(unit)))[:prompt]
        and request["output_budget"] == budget,
        "probe input or output budget",
    )
    input_hash = hashlib.sha256((out / "input.json").read_bytes()).hexdigest()
    require(result["model_input_sha256"] == input_hash, "input file disagrees with result")
    phases = ["prefill", *[f"decode_{i}" for i in range(1, budget)], "boundary"]
    steps = result["steps"]
    require(
        [s["phase"] for s in steps] == phases
        and [s["kv_tokens"] for s in steps] == list(range(prompt, cap + 1))
        and result["final_kv_tokens"] == cap
        and len(result["output_ids"]) == budget,
        "probe progression",
    )
    rec = {
        "input_sha256": input_hash,
        "output_ids": result["output_ids"],
        "layers": setup["num_layers"],
        "parameters_checked": len(weights["parameters"]),
        "buffers_checked": len(weights["buffers"]),
    }
    for phase, tokens in [("prefill", prompt), ("boundary", cap)]:
        rec[phase] = cache_bytes(read(out / (phase + "-cache.json")), mode, cfg, setup, tokens)
    mem = result["allocator_at_completion"]
    rec["peak_allocated_bytes"] = mem["peak_allocated"]
    rec["peak_reserved_bytes"] = mem["peak_reserved"]
    with (out / "nvidia-smi.csv").open() as f:
        smi = list(csv.DictReader(f, skipinitialspace=True))
    rec["nvidia_smi_samples"] = len(smi)
    rec["device_sampled_peak_MiB"] = max(int(s["memory.used [MiB]"]) for s in smi)
    rec["temperature_range_C"] = [
        min(int(s["temperature.gpu"]) for s in smi),
        max(int(s["temperature.gpu"]) for s in smi),
    ]
    if traced:
        rec["dispatch"] = dispatch_evidence(out, mode, phases, setup, prompt)
    return rec


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    root = parser.parse_args().run
    repo = Path(__file__).resolve().parents[1]
    cfg = read(repo / "g1/config.json")
    data = {}
    for pair in ("plain-01", "trace-01"):
        journal = read(root / pair / "launch.json")
        require(journal["model_sha256"] == cfg["model_files_sha256"], "asset hashes")
        for name, sha in journal["code_sha256"].items():
            src = repo / "g1" / Path(name).name
            actual_sha = hashlib.sha256(src.read_bytes()).hexdigest()
            if actual_sha != sha:
                entries = read(Path("docs/provenance.json"))["documented_transformations"]
                transform = entries.get(src.relative_to(Path.cwd()).as_posix(), {})
                require(
                    transform.get("acquisition_sha256") == sha
                    and transform.get("distribution_sha256") == actual_sha,
                    f"Unrecognized probe source fingerprint: {src}",
                )
        data[pair] = {}
        for mode in cfg["paths"]:
            status = journal["paths"][mode]
            require(
                status["exit"] == 0
                and all(status[k]["AC1/online"] == "1" for k in ("power_start", "power_end")),
                f"{pair}/{mode}: process exit or AC status",
            )
            data[pair][mode] = survey(root / pair / mode, mode, cfg, pair == "trace-01")
    require(
        len({row["input_sha256"] for d in data.values() for row in d.values()}) == 1,
        "unpaired probe input",
    )
    for mode in cfg["paths"]:
        for key in ("output_ids", "prefill", "boundary"):
            require(
                data["plain-01"][mode][key] == data["trace-01"][mode][key],
                f"trace changed {mode}/{key}",
            )
    print(
        json.dumps(
            {
                "check": "GPU cache-path evidence consistency",
                "context_cap": cfg["context_cap"],
                "measurements": data,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()

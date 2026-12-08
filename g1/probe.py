"""Execute one G1 cache path in its own process. Outputs go to a fresh run directory."""

import argparse
from contextlib import nullcontext
import hashlib
import importlib.metadata as metadata
import json
from pathlib import Path
import time

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel
from transformers import (
    AutoConfig,
    AutoModelForCausalLM,
    AutoTokenizer,
    DynamicCache,
    QuantizedCache,
)

from audit import DeviceMemory, DispatchTrace, describe_cache


def write_json(path, obj):
    with path.open("x") as stream:
        json.dump(obj, stream, indent=1, ensure_ascii=False)
        stream.write("\n")


def check_budget(input_tokens, output_tokens, limit):
    if input_tokens + output_tokens > limit:
        raise ValueError("requested input plus output exceeds shared context cap")


def allocator():
    free, total = torch.cuda.mem_get_info()
    return {
        "allocated": torch.cuda.memory_allocated(),
        "reserved": torch.cuda.memory_reserved(),
        "peak_allocated": torch.cuda.max_memory_allocated(),
        "peak_reserved": torch.cuda.max_memory_reserved(),
        "driver_free": free,
        "driver_total": total,
    }


def run(args):
    cfg = json.loads(args.config.read_text())
    device = torch.device(cfg["device"])
    torch.cuda.set_device(device)
    torch.manual_seed(cfg["seed"])
    versions = {p: metadata.version(p) for p in ("torch", "transformers", "hqq")}
    for name, version in versions.items():
        if cfg[name] != version:
            raise RuntimeError(f"Unregistered {name} version {version}")
    assert cfg["batch"] == 1 and cfg["attention"] == "sdpa/FLASH_ATTENTION"
    cap, nout = cfg["context_cap"], cfg["greedy_tokens"]
    prompt_len = cap - nout
    check_budget(prompt_len, nout, cap)
    try:
        check_budget(prompt_len + 1, nout, cap)
    except ValueError as exc:
        guard = str(exc)
    else:
        raise RuntimeError("common cap guard accepted an oversized request")

    tokeniser = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    unit = tokeniser.encode(cfg["probe_text"], add_special_tokens=False)
    ids = (unit * ((prompt_len + len(unit) - 1) // len(unit)))[:prompt_len]
    native_config = AutoConfig.from_pretrained(args.model, local_files_only=True)
    original_cap = native_config.max_position_embeddings
    assert 0 < prompt_len < cap <= original_cap
    native_config.max_position_embeddings = cap
    weights_dtype = getattr(torch, cfg["weights_dtype"])
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        local_files_only=True,
        config=native_config,
        dtype=weights_dtype,
        device_map={"": str(device)},
        attn_implementation="sdpa",
    ).eval()
    path_spec = cfg["paths"][args.mode]
    if args.mode == "bf16":
        cache = DynamicCache(config=model.config, offloading=False)
    else:
        keys = ("backend", "nbits", "axis_key", "axis_value", "q_group_size", "residual_length")
        cache = QuantizedCache(config=model.config, **{key: path_spec[key] for key in keys})
    driver = DeviceMemory()
    names = {name: driver.describe(x) for name, x in model.named_parameters()}
    buffers = {name: driver.describe(x) for name, x in model.named_buffers()}
    write_json(args.out / "model-residency.json", {"parameters": names, "buffers": buffers})
    if not all(
        x["device"] == str(device) and x["dtype"] == str(weights_dtype) for x in names.values()
    ):
        raise RuntimeError("weights do not all match CUDA device and requested dtype")
    if any(x["device"] != str(device) for x in buffers.values()):
        raise RuntimeError("model has a non-CUDA buffer")
    assert len(cache.layers) == len(model.model.layers) == model.config.num_hidden_layers
    setup = {
        "versions": versions,
        "torch_git": torch.version.git_version,
        "cuda_build": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(),
        "capability": torch.cuda.get_device_capability(),
        "cuda_allocator": torch.cuda.get_allocator_backend(),
        "seed": cfg["seed"],
        "batch": cfg["batch"],
        "model_class": type(model).__name__,
        "revision": cfg["revision"],
        "device_map": model.hf_device_map,
        "weights_dtype": str(model.dtype),
        "tokenizer": type(tokeniser).__name__,
        "original_model_context": original_cap,
        "configured_context": model.config.max_position_embeddings,
        "oversized_request_check": guard,
        "attention": model.config._attn_implementation,
        "sdpa_backends_allowed": ["FLASH_ATTENTION"],
        "cache_class": type(cache).__name__,
        "cache_offloading": cache.offloading,
        "request": path_spec,
        "trace": args.trace,
        "num_layers": model.config.num_hidden_layers,
        "kv_heads": model.config.num_key_value_heads,
        "head_dim": model.config.hidden_size // model.config.num_attention_heads,
        "allocator_after_load": allocator(),
    }
    write_json(args.out / "setup.json", setup)
    write_json(args.out / "input.json", {"prompt_ids": ids, "unit": unit, "output_budget": nout})
    next_input = torch.tensor([ids], device=device)
    outputs, steps = [], []
    trace = DispatchTrace(args.out) if args.trace else None
    if trace:
        trace.instrument(model, cache)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    try:
        with torch.inference_mode(), sdpa_kernel(SDPBackend.FLASH_ATTENTION):
            for i in range(nout + 1):
                phase = "prefill" if i == 0 else ("boundary" if i == nout else f"decode_{i}")
                if trace:
                    trace.phase = phase
                started = time.time_ns()
                with trace if trace else nullcontext():
                    response = model(
                        input_ids=next_input,
                        past_key_values=cache,
                        use_cache=True,
                        logits_to_keep=1,
                        return_dict=True,
                    )
                    assert response.past_key_values is cache
                    if i < nout:
                        next_input = response.logits[:, -1, :].argmax(dim=-1, keepdim=True)
                        outputs.append(next_input)
                torch.cuda.synchronize()
                ended = time.time_ns()
                current = cache.get_seq_length()
                assert current == prompt_len + i
                if not torch.isfinite(response.logits).all().item():
                    raise RuntimeError("non-finite logits at " + phase)
                del response
                steps.append(
                    {
                        "phase": phase,
                        "start_unix_ns": started,
                        "end_unix_ns": ended,
                        "kv_tokens": current,
                        "allocator": allocator(),
                    }
                )
                if i in (0, nout):
                    write_json(args.out / (phase + "-cache.json"), describe_cache(cache, driver))
    finally:
        if trace:
            trace.close(args.out)
    out_ids = [x.item() for x in outputs]
    write_json(
        args.out / "result.json",
        {
            "steps": steps,
            "output_ids": out_ids,
            "output_text": tokeniser.decode(out_ids),
            "final_kv_tokens": cache.get_seq_length(),
            "model_input_sha256": hashlib.sha256(
                (args.out / "input.json").read_bytes()
            ).hexdigest(),
            "allocator_at_completion": allocator(),
        },
    )
    print(
        f"{args.mode}: {len(model.model.layers)} layers, KV length {cache.get_seq_length()}, IDs {out_ids}",
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["bf16", "hqq4"], required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--trace", action="store_true")
    run(parser.parse_args())

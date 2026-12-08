#!/usr/bin/env python3
"""Probe GPU memory classification, profiler support, and cache behavior."""

import ctypes
import gc
import json
from pathlib import Path
import argparse
import os

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel
from transformers import AutoConfig, AutoModelForCausalLM, DynamicCache, QuantizedCache

REPO = Path(__file__).resolve().parents[1]
MODEL_DIR = Path(os.environ.get("EDGE_MODEL_DIR", REPO / ".cache/model"))


def query_ptr(tensor):
    lib = ctypes.CDLL("libcuda.so.1")
    fn = lib.cuPointerGetAttribute
    fn.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_uint64]
    fn.restype = ctypes.c_int
    ptr = tensor.untyped_storage().data_ptr()
    out = {"device": str(tensor.device), "is_pinned": tensor.is_pinned(), "ptr": hex(ptr)}
    for name, attr in [("cuda_memory_type", 2), ("is_managed", 8), ("device_ordinal", 9)]:
        val = ctypes.c_int()
        rc = fn(ctypes.byref(val), attr, ptr)
        out[name] = val.value if rc == 0 else {"cuda_error": rc}
    return out


def check_driver_pointer_discrimination():
    t_gpu = torch.ones((16,), dtype=torch.bfloat16, device="cuda:0")
    t_pin = torch.ones((16,), dtype=torch.bfloat16, pin_memory=True)
    t_cpu = torch.ones((16,), dtype=torch.bfloat16)
    res = {
        "cuda_device_tensor": query_ptr(t_gpu),
        "cpu_pinned_tensor": query_ptr(t_pin),
        "cpu_pageable_tensor": query_ptr(t_cpu),
    }
    del t_gpu, t_pin, t_cpu
    torch.cuda.empty_cache()
    return res


def check_cupti_and_flash_sdpa():
    # 1. Reproduce CUPTI profiler status
    x = torch.randn((128, 128), device="cuda:0", dtype=torch.bfloat16)
    with torch.profiler.profile(
        activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]
    ) as prof:
        y = x @ x
        torch.cuda.synchronize()
    cuda_events = [
        e.key for e in prof.key_averages() if e.device_type == torch.profiler.DeviceType.CUDA
    ]

    # 2. Verify FLASH_ATTENTION enforces Flash and rejects unsupported float32
    q_bf16 = torch.randn((1, 12, 128, 128), device="cuda:0", dtype=torch.bfloat16)
    k_bf16 = torch.randn((1, 2, 128, 128), device="cuda:0", dtype=torch.bfloat16)
    v_bf16 = torch.randn((1, 2, 128, 128), device="cuda:0", dtype=torch.bfloat16)
    with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
        o = torch.nn.functional.scaled_dot_product_attention(
            q_bf16, k_bf16, v_bf16, is_causal=True, enable_gqa=True
        )
    flash_bf16_ok = o.shape == q_bf16.shape and o.dtype == torch.bfloat16

    q_fp32 = q_bf16.float()
    k_fp32 = k_bf16.float()
    v_fp32 = v_bf16.float()
    try:
        with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
            _ = torch.nn.functional.scaled_dot_product_attention(
                q_fp32, k_fp32, v_fp32, is_causal=True, enable_gqa=True
            )
        flash_rejects_fp32 = False
        fp32_err = None
    except RuntimeError as e:
        flash_rejects_fp32 = True
        fp32_err = str(e)[:200]

    del x, y, q_bf16, k_bf16, v_bf16, o, q_fp32, k_fp32, v_fp32
    torch.cuda.empty_cache()
    return {
        "cupti_cuda_events_count": len(cuda_events),
        "flash_bf16_gqa_ok": flash_bf16_ok,
        "flash_rejects_fp32": flash_rejects_fp32,
        "fp32_err": fp32_err,
    }


def check_g2_readiness_edge_cases():
    cfg = AutoConfig.from_pretrained(MODEL_DIR, local_files_only=True)
    cfg.max_position_embeddings = 4096
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_DIR,
        local_files_only=True,
        config=cfg,
        dtype=torch.bfloat16,
        device_map={"": "cuda:0"},
        attn_implementation="sdpa",
    ).eval()
    torch.cuda.synchronize()
    baseline_alloc = torch.cuda.memory_allocated()

    results = {"baseline_allocated_bytes": baseline_alloc}

    # Test 1: Does model itself reject 4097 tokens when max_position_embeddings=4096?
    try:
        cache = DynamicCache(config=model.config, offloading=False)
        inp = torch.full((1, 4097), 100, dtype=torch.long, device="cuda:0")
        with torch.inference_mode(), sdpa_kernel(SDPBackend.FLASH_ATTENTION):
            out = model(input_ids=inp, past_key_values=cache, use_cache=True, logits_to_keep=1)
        results["model_allows_4097_despite_config_cap_4096"] = True
        del out, inp, cache
    except Exception as e:
        results["model_allows_4097_despite_config_cap_4096"] = False
        results["model_4097_error"] = repr(e)
    gc.collect()
    torch.cuda.synchronize()
    results["after_bf16_del_allocated_bytes"] = torch.cuda.memory_allocated()
    results["bf16_exact_release"] = results["after_bf16_del_allocated_bytes"] == baseline_alloc

    # Test 2: HQQ4 with ODD prompt length (e.g. 1001 tokens) + decode steps
    hqq_odd = {}
    try:
        cache = QuantizedCache(
            config=model.config,
            backend="hqq",
            nbits=4,
            axis_key=1,
            axis_value=1,
            q_group_size=64,
            residual_length=128,
        )
        inp = torch.full((1, 1001), 100, dtype=torch.long, device="cuda:0")
        with torch.inference_mode(), sdpa_kernel(SDPBackend.FLASH_ATTENTION):
            out = model(input_ids=inp, past_key_values=cache, use_cache=True, logits_to_keep=1)
            nxt = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
            out2 = model(input_ids=nxt, past_key_values=cache, use_cache=True, logits_to_keep=1)
        hqq_odd["ok"] = True
        hqq_odd["final_kv_tokens"] = cache.get_seq_length()
        del out, out2, nxt, inp, cache
    except Exception as e:
        hqq_odd["ok"] = False
        hqq_odd["error"] = repr(e)
    gc.collect()
    torch.cuda.synchronize()
    hqq_odd["after_del_allocated_bytes"] = torch.cuda.memory_allocated()
    hqq_odd["exact_release"] = hqq_odd["after_del_allocated_bytes"] == baseline_alloc
    results["hqq4_odd_prompt_1001"] = hqq_odd

    # Test 3: HQQ4 crossing residual_length (use small residual_length=4 to test re-quantize path quickly)
    hqq_requant = {}
    try:
        cache = QuantizedCache(
            config=model.config,
            backend="hqq",
            nbits=4,
            axis_key=1,
            axis_value=1,
            q_group_size=64,
            residual_length=4,
        )
        inp = torch.full((1, 1001), 100, dtype=torch.long, device="cuda:0")
        with torch.inference_mode(), sdpa_kernel(SDPBackend.FLASH_ATTENTION):
            out = model(input_ids=inp, past_key_values=cache, use_cache=True, logits_to_keep=1)
            nxt = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
            for _ in range(5):
                out = model(input_ids=nxt, past_key_values=cache, use_cache=True, logits_to_keep=1)
                nxt = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
        hqq_requant["ok"] = True
        hqq_requant["final_kv_tokens"] = cache.get_seq_length()
        hqq_requant["layer0_residual_shape"] = list(cache.layers[0].keys.shape)
        hqq_requant["layer0_packed_meta_shape"] = list(cache.layers[0]._quantized_keys[1]["shape"])
        del out, nxt, inp, cache
    except Exception as e:
        hqq_requant["ok"] = False
        hqq_requant["error"] = repr(e)
    gc.collect()
    torch.cuda.synchronize()
    hqq_requant["after_del_allocated_bytes"] = torch.cuda.memory_allocated()
    hqq_requant["exact_release"] = hqq_requant["after_del_allocated_bytes"] == baseline_alloc
    results["hqq4_requant_crossing_residual_odd"] = hqq_requant

    # Test 4: HQQ4 with short prompt (e.g. 64 tokens, < residual_length=128)
    hqq_short = {}
    try:
        cache = QuantizedCache(
            config=model.config,
            backend="hqq",
            nbits=4,
            axis_key=1,
            axis_value=1,
            q_group_size=64,
            residual_length=128,
        )
        inp = torch.full((1, 64), 100, dtype=torch.long, device="cuda:0")
        with torch.inference_mode(), sdpa_kernel(SDPBackend.FLASH_ATTENTION):
            out = model(input_ids=inp, past_key_values=cache, use_cache=True, logits_to_keep=1)
        hqq_short["ok"] = True
        hqq_short["layer0_packed_meta_shape"] = list(cache.layers[0]._quantized_keys[1]["shape"])
        del out, inp, cache
    except Exception as e:
        hqq_short["ok"] = False
        hqq_short["error"] = repr(e)
    gc.collect()
    torch.cuda.synchronize()
    hqq_short["exact_release"] = torch.cuda.memory_allocated() == baseline_alloc
    results["hqq4_short_prompt_64"] = hqq_short

    del model
    gc.collect()
    torch.cuda.empty_cache()
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="New JSON result file")
    args = parser.parse_args()
    report = {
        "driver_pointer_discrimination": check_driver_pointer_discrimination(),
        "cupti_and_flash_sdpa": check_cupti_and_flash_sdpa(),
        "g2_readiness_edge_cases": check_g2_readiness_edge_cases(),
    }
    with args.out.open("x", encoding="utf-8") as output:
        output.write(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

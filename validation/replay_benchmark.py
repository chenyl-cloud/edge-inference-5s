#!/usr/bin/env python3
"""Replay selected benchmark blocks and probe HQQ quantization behavior."""

import gc
import json
from pathlib import Path
import argparse
import os
import sys

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel
from transformers import DynamicCache, QuantizedCache

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "g2"))
from common import render  # noqa: E402
from engine import Service  # noqa: E402

RUN = REPO / "runs/G2-20261208"
MODEL = Path(os.environ.get("EDGE_MODEL_DIR", REPO / ".cache/model"))


def test_cache(srv, x0, name, cache):
    outs = []
    x = x0
    txt = ""
    with torch.inference_mode(), sdpa_kernel(SDPBackend.FLASH_ATTENTION):
        for _ in range(16):
            r = srv.model(input_ids=x, past_key_values=cache, use_cache=True, logits_to_keep=1)
            x = r.logits[:, -1, :].argmax(dim=-1, keepdim=True)
            t = x.item()
            outs.append(t)
            txt = srv.tokenizer.decode(outs, skip_special_tokens=True)
            if "\n" in txt.lstrip():
                break
    del cache
    gc.collect()
    return {"name": name, "output_ids": outs, "text": txt}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="New JSON result file")
    args = parser.parse_args()
    frozen = json.loads((RUN / "frozen.json").read_text(encoding="utf-8"))
    g1 = json.loads((REPO / "g1/config.json").read_text(encoding="utf-8"))
    pub_map = {
        r["id"]: r
        for r in map(
            json.loads,
            (RUN / "formal-design/public.jsonl").read_text(encoding="utf-8").splitlines(),
        )
    }
    sched = json.loads((RUN / "formal-design/schedule.json").read_text(encoding="utf-8"))

    srv = Service(MODEL, frozen, g1)
    warm = {
        "id": "warmup-synthetic",
        "document": "One of the special magic numbers for silver-lamp is: 1234567.",
        "query": "What is the special magic number for silver-lamp?",
    }
    w = None
    for m in ["full_bf16", "full_hqq4", "bm25_bf16", "bm25_hqq4"]:
        w = srv.request(warm, m, frozen["common_cap"])
    base = w["post_allocated"]

    target_qids = ["formal_a-4096-middle-0", "formal_b-4096-middle-1"]
    for b in sched:
        if "-4608-" in b["qid"]:
            target_qids.append(b["qid"])
            break

    spot_results = []
    for b_idx, blk in enumerate(sched):
        if blk["qid"] not in target_qids:
            continue
        for s_idx, mode in enumerate(blk["modes"]):
            sealed = json.loads(
                (RUN / "formal-01" / f"{b_idx:03d}-{s_idx}-{mode}.json").read_text(encoding="utf-8")
            )
            live = srv.request(pub_map[blk["qid"]], mode, blk["cap"])
            spot_results.append(
                {
                    "block": b_idx,
                    "slot": s_idx,
                    "qid": blk["qid"],
                    "mode": mode,
                    "cap": blk["cap"],
                    "status": live["status"],
                    "status_match": live["status"] == sealed["status"],
                    "tokens_sent": live["tokens_sent"],
                    "tokens_sent_match": live["tokens_sent"] == sealed["tokens_sent"],
                    "output_ids_match": live["output_ids"] == sealed["output_ids"],
                    "output_text_match": live["output_text"] == sealed["output_text"],
                    "parsed": live["parsed"],
                    "parsed_match": live["parsed"] == sealed["parsed"],
                    "cleanup_ok": live["cleanup_ok"],
                    "baseline_exact": live["post_allocated"] == base == sealed["post_allocated"],
                    "live_ms": round((live["client_observed"] - live["start"]) / 1e6, 2),
                    "sealed_ms": round((sealed["client_observed"] - sealed["start"]) / 1e6, 2),
                }
            )

    prompt = render(warm["document"], warm["query"])
    ids = srv.tokenizer.encode(prompt)
    x0 = torch.tensor([ids], device="cuda:0")

    diag_variants = [
        test_cache(srv, x0, "bf16", DynamicCache(config=srv.model.config, offloading=False))
    ]
    for label, kw in [
        (
            "hqq4_ax11_g64",
            dict(
                backend="hqq",
                nbits=4,
                axis_key=1,
                axis_value=1,
                q_group_size=64,
                residual_length=128,
            ),
        ),
        (
            "hqq4_ax01_g64",
            dict(
                backend="hqq",
                nbits=4,
                axis_key=0,
                axis_value=1,
                q_group_size=64,
                residual_length=128,
            ),
        ),
        (
            "hqq4_ax00_g64",
            dict(
                backend="hqq",
                nbits=4,
                axis_key=0,
                axis_value=0,
                q_group_size=64,
                residual_length=128,
            ),
        ),
        (
            "hqq8_ax11_g64",
            dict(
                backend="hqq",
                nbits=8,
                axis_key=1,
                axis_value=1,
                q_group_size=64,
                residual_length=128,
            ),
        ),
    ]:
        try:
            c = QuantizedCache(config=srv.model.config, **kw)
            diag_variants.append(test_cache(srv, x0, label, c))
        except Exception as e:
            diag_variants.append({"name": label, "error": repr(e)})

    c_bf = DynamicCache(config=srv.model.config, offloading=False)
    c_11 = QuantizedCache(
        config=srv.model.config,
        backend="hqq",
        nbits=4,
        axis_key=1,
        axis_value=1,
        q_group_size=64,
        residual_length=128,
    )
    c_01 = QuantizedCache(
        config=srv.model.config,
        backend="hqq",
        nbits=4,
        axis_key=0,
        axis_value=1,
        q_group_size=64,
        residual_length=128,
    )
    with torch.inference_mode(), sdpa_kernel(SDPBackend.FLASH_ATTENTION):
        srv.model(input_ids=x0, past_key_values=c_bf, use_cache=True, logits_to_keep=1)
        srv.model(input_ids=x0, past_key_values=c_11, use_cache=True, logits_to_keep=1)
        srv.model(input_ids=x0, past_key_values=c_01, use_cache=True, logits_to_keep=1)

    kv_err = {
        "ax11_k_rel_l2": [],
        "ax11_v_rel_l2": [],
        "ax01_k_rel_l2": [],
        "ax01_v_rel_l2": [],
        "k_max_abs": [],
    }
    for i in range(28):
        kb, vb = c_bf.layers[i].keys.float(), c_bf.layers[i].values.float()
        k11 = c_11.layers[i]._dequantize(c_11.layers[i]._quantized_keys).float()
        v11 = c_11.layers[i]._dequantize(c_11.layers[i]._quantized_values).float()
        k01 = c_01.layers[i]._dequantize(c_01.layers[i]._quantized_keys).float()
        v01 = c_01.layers[i]._dequantize(c_01.layers[i]._quantized_values).float()
        kv_err["ax11_k_rel_l2"].append(round((k11 - kb).norm().item() / kb.norm().item(), 4))
        kv_err["ax11_v_rel_l2"].append(round((v11 - vb).norm().item() / vb.norm().item(), 4))
        kv_err["ax01_k_rel_l2"].append(round((k01 - kb).norm().item() / kb.norm().item(), 4))
        kv_err["ax01_v_rel_l2"].append(round((v01 - vb).norm().item() / vb.norm().item(), 4))
        kv_err["k_max_abs"].append(round(kb.abs().max().item(), 2))

    del c_bf, c_11, c_01, x0
    gc.collect()
    torch.cuda.synchronize()
    srv.pool.shutdown()

    payload = {
        "baseline_bytes": base,
        "spot_replay_12_reqs": spot_results,
        "spot_all_exact": all(
            r["status_match"]
            and r["tokens_sent_match"]
            and r["output_ids_match"]
            and r["output_text_match"]
            and r["parsed_match"]
            and r["cleanup_ok"]
            and r["baseline_exact"]
            for r in spot_results
        ),
        "hqq_variants_on_warmup": diag_variants,
        "kv_err_summary": {
            "ax11_k_rel_l2_min_mean_max": [
                min(kv_err["ax11_k_rel_l2"]),
                round(sum(kv_err["ax11_k_rel_l2"]) / 28, 4),
                max(kv_err["ax11_k_rel_l2"]),
            ],
            "ax11_v_rel_l2_min_mean_max": [
                min(kv_err["ax11_v_rel_l2"]),
                round(sum(kv_err["ax11_v_rel_l2"]) / 28, 4),
                max(kv_err["ax11_v_rel_l2"]),
            ],
            "ax01_k_rel_l2_min_mean_max": [
                min(kv_err["ax01_k_rel_l2"]),
                round(sum(kv_err["ax01_k_rel_l2"]) / 28, 4),
                max(kv_err["ax01_k_rel_l2"]),
            ],
            "ax01_v_rel_l2_min_mean_max": [
                min(kv_err["ax01_v_rel_l2"]),
                round(sum(kv_err["ax01_v_rel_l2"]) / 28, 4),
                max(kv_err["ax01_v_rel_l2"]),
            ],
            "k_max_abs_max": max(kv_err["k_max_abs"]),
        },
        "kv_err_by_layer": kv_err,
    }
    with args.out.open("x", encoding="utf-8") as output:
        output.write(json.dumps(payload, indent=2, ensure_ascii=False) + "\n")
    print(
        json.dumps(
            {
                "baseline_bytes": payload["baseline_bytes"],
                "spot_count": len(payload["spot_replay_12_reqs"]),
                "spot_all_exact": payload["spot_all_exact"],
                "hqq_variants_on_warmup": payload["hqq_variants_on_warmup"],
                "kv_err_summary": payload["kv_err_summary"],
            },
            indent=2,
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()

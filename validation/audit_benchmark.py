#!/usr/bin/env python3
"""Independently reconstruct the benchmark outcomes without importing the reference scorer."""

from array import array
from collections import Counter, defaultdict
import csv
import hashlib
import json
import math
from pathlib import Path
import argparse
import os
import re
from statistics import median

from transformers import AutoTokenizer

REPO = Path(__file__).resolve().parents[1]
RUN = REPO / "runs/G2-20261208"
RULER_DIR = Path(os.environ.get("EDGE_RULER_DIR", REPO / ".cache/ruler-g2"))
MODEL = Path(os.environ.get("EDGE_MODEL_DIR", REPO / ".cache/model"))
MODES = ["full_bf16", "full_hqq4", "bm25_bf16", "bm25_hqq4"]
PREFIX = "Find the requested seven-digit number in the records below.\n\n"
SUFFIX = "\n\nQuestion: {}\nAnswer with only the seven-digit number.\nAnswer:"
SENT_RE = re.compile(r"One of the special magic numbers for (.+?) is: (\d{7})\.")
PARSE_RE = re.compile(r"\s*([0-9]{7})[.!]?\s*")


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def load_json(p: Path):
    return json.loads(p.read_text(encoding="utf-8"))


def load_jsonl(p: Path):
    return [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]


def clean_bm25_retrieve(
    doc: str, query: str, chunk_lines: int, overlap_lines: int, k1: float, b: float, top_k: int
):
    lines = list(re.finditer(r"[^\n]+", doc))
    stride = chunk_lines - overlap_lines
    chunks = []
    for i in range(0, len(lines), stride):
        last = min(i + chunk_lines, len(lines))
        a, c_end = lines[i].start(), lines[last - 1].end()
        terms = re.findall(r"[a-z0-9]+", doc[a:c_end].lower())
        chunks.append((a, c_end, Counter(terms), len(terms)))
        if last == len(lines):
            break
    df = Counter(t for _, _, cnt, _ in chunks for t in cnt)
    avgdl = sum(c[3] for c in chunks) / len(chunks)
    qterms = sorted(set(re.findall(r"[a-z0-9]+", query.lower())))
    n_docs = len(chunks)

    def bm25(idx):
        _, _, tf, dl = chunks[idx]
        denom_base = k1 * (1.0 - b + b * dl / avgdl)
        s = 0.0
        for t in qterms:
            if t in tf:
                idf = math.log(1.0 + (n_docs - df[t] + 0.5) / (df[t] + 0.5))
                s += idf * (k1 + 1.0) * tf[t] / (tf[t] + denom_base)
        return s

    ranked = sorted(range(n_docs), key=lambda i: (-bm25(i), i))
    return [(chunks[i][0], chunks[i][1]) for i in ranked[:top_k]], n_docs


def merge_spans(doc: str, ranked):
    merged = []
    for a, b in sorted(ranked):
        if merged and a <= merged[-1][1]:
            merged[-1][1] = max(b, merged[-1][1])
        else:
            merged.append([a, b])
    return "\n".join(doc[a:b] for a, b in merged), merged


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="New JSON result file")
    args = parser.parse_args()
    tok = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    frozen = load_json(RUN / "frozen.json")
    seal = load_json(RUN / "formal-seal.json")
    ruler_src = load_json(RUN / "ruler-source.json")

    seal_ok = {k: (sha256_file(REPO / k) == v) for k, v in seal.items()}
    ruler_ok = {
        k: ((RULER_DIR / k).exists() and sha256_file(RULER_DIR / k) == v)
        for k, v in ruler_src["files"].items()
    }

    dev_gold = load_jsonl(RUN / "dev-design/gold.jsonl")
    formal_gold = {r["id"]: r for r in load_jsonl(RUN / "formal-design/gold.jsonl")}
    formal_pub = {r["id"]: r for r in load_jsonl(RUN / "formal-design/public.jsonl")}
    schedule = load_json(RUN / "formal-design/schedule.json")
    end_json = load_json(RUN / "formal-01/end.json")
    baseline = end_json["baseline"]

    all_gold_list = list(formal_gold.values()) + dev_gold
    unique_seeds = len({g["seed"] for g in all_gold_list}) == len(all_gold_list)
    unique_docs = len({g["document_sha256"] for g in all_gold_list}) == len(all_gold_list)

    depth_ok = True
    doc_check_errors = []
    for qid, g in formal_gold.items():
        pub = formal_pub[qid]
        doc = pub["document"]
        if sha256_bytes(doc.encode("utf-8")) != g["document_sha256"]:
            doc_check_errors.append((qid, "doc_sha"))
        matches = list(SENT_RE.finditer(doc))
        hits = [m for m in matches if m.group(1) == g["key"]]
        if len(hits) != 1 or hits[0].group(2) != g["answer"] or doc.count(g["answer"]) != 1:
            doc_check_errors.append((qid, "unique_answer"))
        band_idx = ["front", "middle", "back"].index(g["position"])
        lo_d, hi_d = frozen["depths"][g["split"]][band_idx]
        if not (lo_d <= g["actual_depth"] <= hi_d):
            depth_ok = False
            doc_check_errors.append((qid, "depth_band"))

    req_errors = []
    per_mode_stats = defaultdict(lambda: defaultdict(Counter))
    delivered_times = defaultdict(list)
    output_tokens_sum = Counter()
    delivered_time_sum_s = defaultdict(float)
    slot_balance = defaultdict(Counter)
    carryover_balance = defaultdict(Counter)
    cache_serials = set()
    max_delivered_ms = 0.0
    max_delivered_id = None
    hqq_output_analysis = defaultdict(Counter)
    hqq_substring_hits = []
    hqq_sample_outputs = defaultdict(list)
    bf16_wrong_analysis = defaultdict(Counter)
    rep_rows = []
    per_arm_qid_success = defaultdict(lambda: defaultdict(dict))
    panel_qid_success = defaultdict(lambda: defaultdict(dict))
    cell_hits = defaultdict(Counter)
    cell_n = defaultdict(Counter)
    min_temp, max_temp, max_peak_alloc = 999, -999, 0
    input_token_ranges = defaultdict(lambda: [10**9, 0])

    for b_idx, blk in enumerate(schedule):
        qid = blk["qid"]
        g = formal_gold[qid]
        pub = formal_pub[qid]
        doc, query = pub["document"], pub["query"]
        all_doc_numbers = {m.group(2) for m in SENT_RE.finditer(doc)}
        arm = "main" if g["target"] in frozen["main_lengths"] else "policy_overflow"
        modes_order = blk["modes"]
        if set(modes_order) != set(MODES):
            req_errors.append((b_idx, "incomplete_block_modes"))
        for s_idx, mode in enumerate(modes_order):
            if s_idx > 0:
                carryover_balance[(g["split"], g["target"], g["position"], mode)][
                    modes_order[s_idx - 1]
                ] += 1
            slot_balance[(g["split"], g["target"], g["position"], mode)][s_idx] += 1
            f = RUN / "formal-01" / f"{b_idx:03d}-{s_idx}-{mode}.json"
            x = load_json(f)

            if x["cache_serial"] in cache_serials:
                req_errors.append((f.name, "dup_serial"))
            cache_serials.add(x["cache_serial"])
            if (
                x["initial_lengths"] != [0] * 28
                or x["active_before"] != 0
                or x["active_after"] != 0
            ):
                req_errors.append((f.name, "iso"))
            if (
                x["baseline_allocated"] != baseline
                or x["post_allocated"] != baseline
                or not x["cleanup_ok"]
                or not x["block_clean"]
            ):
                req_errors.append((f.name, "cleanup"))
            if x["admission"]["ac"] != "1" or x["ac_end"] != "1":
                req_errors.append((f.name, "ac"))
            t_c = x["admission"]["temperature_C"]
            min_temp = min(min_temp, t_c)
            max_temp = max(max_temp, t_c)
            if not (25 <= t_c <= 75):
                req_errors.append((f.name, "temp"))
            max_peak_alloc = max(max_peak_alloc, x["peak_allocated"])

            read, prec = mode.split("_")
            if read == "bm25":
                ranked, n_chunks = clean_bm25_retrieve(
                    doc,
                    query,
                    frozen["chunk_lines"],
                    frozen["overlap_lines"],
                    frozen["bm25_k1"],
                    frozen["bm25_b"],
                    frozen["top_k"],
                )
            else:
                ranked, n_chunks = [(0, len(doc))], 0
            while True:
                ctx, spans = merge_spans(doc, ranked)
                prompt = PREFIX + ctx + SUFFIX.format(query)
                ids = tok.encode(prompt)
                if read == "full" or len(ids) <= frozen["retrieval_input_cap"] or len(ranked) == 1:
                    break
                ranked = ranked[:-1]

            if (
                n_chunks != x["new_index_chunks"]
                or spans != x["spans"]
                or len(ids) != x["input_tokens"]
            ):
                req_errors.append((f.name, "retrieval_mismatch"))
            if sha256_bytes(prompt.encode("utf-8")) != x["prompt_sha256"]:
                req_errors.append((f.name, "prompt_sha_mismatch"))
            if sha256_bytes(array("I", ids).tobytes()) != x["ids_sha256"]:
                req_errors.append((f.name, "ids_sha_mismatch"))

            input_token_ranges[(read, g["target"])][0] = min(
                input_token_ranges[(read, g["target"])][0], len(ids)
            )
            input_token_ranges[(read, g["target"])][1] = max(
                input_token_ranges[(read, g["target"])][1], len(ids)
            )

            lo, hi = g["evidence_chars"]
            ev_kept = any(a <= lo and hi <= b for a, b in spans)

            st, start, obs, m = x["status"], x["start"], x["client_observed"], x["marks"]
            expected_overflow = len(ids) + frozen["max_new_tokens"] > x["cap"]
            if expected_overflow != (st == "context_overflow"):
                req_errors.append((f.name, "overflow_mismatch"))
            if st == "context_overflow" and x["tokens_sent"] != 0:
                req_errors.append((f.name, "overflow_sent_nonzero"))
            if st == "complete":
                if obs - start > frozen["deadline_ns"]:
                    req_errors.append((f.name, "complete_over_5s"))
                if not (
                    start
                    <= m["service_enter"]
                    <= m["cache_created"]
                    <= m["index_retrieval_end"]
                    <= m["tokenized"]
                    <= m["input_on_gpu"]
                    <= m["prefill_end"]
                    <= m["first_token"]
                    <= m["reply_ready"]
                    <= obs
                    <= m["drained"]
                    <= m["cleaned"]
                ):
                    req_errors.append((f.name, "marks_non_monotonic"))
                if prec == "hqq4":
                    if (
                        x.get("packing") != "4bit_u8"
                        or x.get("packed_prefix_tokens") != len(ids)
                        or x.get("actual_layer_class") != "HQQQuantizedLayer"
                    ):
                        req_errors.append((f.name, "hqq_format_missing"))
                else:
                    if x.get("actual_layer_class") != "DynamicLayer":
                        req_errors.append((f.name, "bf16_layer_mismatch"))

            dec = (
                tok.decode(x["output_ids"], skip_special_tokens=True)
                if st in ("complete", "late")
                else ""
            )
            if st in ("complete", "late") and dec != x["output_text"]:
                req_errors.append((f.name, "decode_mismatch"))
            pm = PARSE_RE.fullmatch(dec) if st in ("complete", "late") else None
            parsed = pm.group(1) if pm else None
            if parsed != x["parsed"]:
                req_errors.append((f.name, "parse_mismatch"))

            success = st == "complete" and parsed == g["answer"]
            if st == "complete":
                cat = (
                    "on_time_correct"
                    if success
                    else ("on_time_invalid" if parsed is None else "on_time_wrong")
                )
                dur_ms = (obs - start) / 1e6
                if dur_ms > max_delivered_ms:
                    max_delivered_ms = dur_ms
                    max_delivered_id = f.name
                if arm == "main":
                    delivered_times[mode].append(dur_ms)
                    output_tokens_sum[mode] += len(x["output_ids"])
                    delivered_time_sum_s[mode] += (obs - start) / 1e9
            else:
                cat = st

            per_mode_stats[arm][mode][cat] += 1
            per_mode_stats["all"][mode][cat] += 1
            if st == "complete":
                per_mode_stats[arm + "_ev"][mode][(cat, ev_kept)] += 1
            per_arm_qid_success[arm][mode][qid] = success
            if arm == "main":
                panel_qid_success[g["split"]][mode][qid] = success
                cell_hits[(g["target"], g["position"])][mode] += int(success)
                cell_n[(g["target"], g["position"])][mode] += 1

            if st == "complete" and prec == "hqq4":
                if g["answer"] in dec:
                    hqq_substring_hits.append((f.name, qid, mode, g["answer"], dec))
                if "<think>" in dec:
                    hqq_output_analysis[mode]["contains_think_tag"] += 1
                if parsed is not None:
                    hqq_output_analysis[mode][
                        "valid_7digit_is_distractor"
                        if parsed in all_doc_numbers
                        else "valid_7digit_hallucinated"
                    ] += 1
                else:
                    digits_only = re.findall(r"\d+", dec)
                    if any(len(d) > 7 for d in digits_only):
                        hqq_output_analysis[mode]["invalid_gt7_digits"] += 1
                    elif any(len(d) == 7 for d in digits_only):
                        hqq_output_analysis[mode]["invalid_has_7digit_plus_extra"] += 1
                    elif digits_only:
                        hqq_output_analysis[mode]["invalid_short_digits"] += 1
                    else:
                        hqq_output_analysis[mode]["invalid_no_digits"] += 1
                if len(hqq_sample_outputs[mode]) < 12:
                    hqq_sample_outputs[mode].append(
                        {"qid": qid, "gold": g["answer"], "out": dec, "n_tok": len(x["output_ids"])}
                    )

            if st == "complete" and prec == "bf16" and not success:
                bf16_wrong_analysis[mode][
                    "wrong_is_doc_distractor" if parsed in all_doc_numbers else "wrong_not_in_doc"
                ] += 1

            if qid == frozen["predeclared_representative"]:
                rep_rows.append(
                    {
                        "mode": mode,
                        "admission_cache_ms": round((m["cache_created"] - start) / 1e6, 2),
                        "dynamic_index_retrieval_ms": round(
                            (m["index_retrieval_end"] - m["cache_created"]) / 1e6, 2
                        ),
                        "assembly_tokenization_ms": round(
                            (m["tokenized"] - m["index_retrieval_end"]) / 1e6, 2
                        ),
                        "transfer_ms": round((m["input_on_gpu"] - m["tokenized"]) / 1e6, 2),
                        "prefill_to_first_token_ms": round(
                            (m["first_token"] - m["input_on_gpu"]) / 1e6, 2
                        ),
                        "remaining_decode_parse_delivery_ms": round(
                            (obs - m["first_token"]) / 1e6, 2
                        ),
                        "total_observed_ms": round((obs - start) / 1e6, 2),
                    }
                )

    main_perf = {}
    for mode in MODES:
        ts = sorted(delivered_times[mode])
        main_perf[mode] = {
            "n_delivered": len(ts),
            "median_ms": round(median(ts), 1),
            "p95_69th_ms": round(ts[68], 1),
            "output_tokens": output_tokens_sum[mode],
            "tok_per_s": round(output_tokens_sum[mode] / delivered_time_sum_s[mode], 1),
        }

    bf_bm25_only = sum(
        per_arm_qid_success["main"]["bm25_bf16"][q]
        and not per_arm_qid_success["main"]["full_bf16"][q]
        for q in per_arm_qid_success["main"]["bm25_bf16"]
    )
    bf_full_only = sum(
        per_arm_qid_success["main"]["full_bf16"][q]
        and not per_arm_qid_success["main"]["bm25_bf16"][q]
        for q in per_arm_qid_success["main"]["bm25_bf16"]
    )

    wclock = load_json(RUN / "formal-write-clock.json")["mtime_ns"]
    fclock = load_json(RUN / "formal-clock.json")
    eclock = load_json(RUN / "clock-end.json")
    prev_t = wclock["warmup.json"]
    max_env_ms = 0.0
    for b_idx, blk in enumerate(schedule):
        for s_idx, mode in enumerate(blk["modes"]):
            cur_t = wclock[f"{b_idx:03d}-{s_idx}-{mode}.json"]
            max_env_ms = max(max_env_ms, (cur_t - prev_t) / 1e6)
            prev_t = cur_t
    drift_ms = (
        (eclock["epoch_ns"] - fclock["unix_ns"]) - (eclock["monotonic_ns"] - fclock["monotonic_ns"])
    ) / 1e6

    tctrl = load_json(RUN / "dev-01/timeout-controls.json")
    tctrl_deltas = [
        {
            "mode": c["mode"],
            "status": c["status"],
            "held_delta_bytes": c["held_active_bytes"] - c["baseline_allocated"],
            "cleanup_ok": c["cleanup_ok"],
            "right_censored": c["right_censored"],
        }
        for c in tctrl
    ]

    dev_32k = []
    for fn in ("000-0-full_bf16.json", "000-1-full_hqq4.json"):
        d = load_json(RUN / "dev-01" / fn)
        dev_32k.append(
            {
                "mode": d["mode"],
                "input_tokens": d["input_tokens"],
                "status": d["status"],
                "right_censored": d["right_censored"],
                "client_obs_ms": round((d["client_observed"] - d["start"]) / 1e6, 2),
                "drained_after_start_ms": round((d["marks"]["drained"] - d["start"]) / 1e6, 2),
                "active_before_release_delta_bytes": d["active_before_release"]
                - d["baseline_allocated"],
                "cleanup_ok": d["cleanup_ok"],
            }
        )

    with (RUN / "formal-01/nvidia-smi.csv").open(encoding="utf-8") as f:
        smi_rows = list(csv.DictReader(f, skipinitialspace=True))
    smi_max_mem = max(int(r["memory.used [MiB]"]) for r in smi_rows)

    summary = {
        "seal_count": len(seal_ok),
        "seal_all_ok": all(seal_ok.values()),
        "ruler_count": len(ruler_ok),
        "ruler_all_ok": all(ruler_ok.values()),
        "unique_seeds_108": unique_seeds,
        "unique_docs_108": unique_docs,
        "depth_bands_ok": depth_ok,
        "doc_check_errors": doc_check_errors,
        "req_errors_count": len(req_errors),
        "req_errors_sample": req_errors[:10],
        "slot_balance_all_exact": all(
            c == Counter({0: 1, 1: 1, 2: 1, 3: 1}) for c in slot_balance.values()
        ),
        "williams_carryover_all_exact": all(
            all(v == 1 for v in c.values()) and len(c) == 3 for c in carryover_balance.values()
        ),
        "temp_range_admission_C": [min_temp, max_temp],
        "max_peak_allocated_MiB": round(max_peak_alloc / 2**20, 2),
        "smi_max_mem_MiB": smi_max_mem,
        "max_delivered_ms": round(max_delivered_ms, 3),
        "max_delivered_file": max_delivered_id,
        "max_write_envelope_ms": round(max_env_ms, 3),
        "wsl_epoch_minus_mono_drift_ms": round(drift_ms, 2),
        "input_token_ranges": {f"{k[0]}_{k[1]}": v for k, v in sorted(input_token_ranges.items())},
        "main_counts": {m: dict(per_mode_stats["main"][m]) for m in MODES},
        "overflow_counts": {m: dict(per_mode_stats["policy_overflow"][m]) for m in MODES},
        "all_counts": {m: dict(per_mode_stats["all"][m]) for m in MODES},
        "main_ev_kept": {
            m: {str(k): v for k, v in per_mode_stats["main_ev"][m].items()} for m in MODES
        },
        "main_perf": main_perf,
        "main_bf16_paired": {
            "bm25_only": bf_bm25_only,
            "full_only": bf_full_only,
            "delta_pp": round(100 * (bf_bm25_only - bf_full_only) / 72, 2),
        },
        "panel_hits": {
            p: {m: sum(d.values()) for m, d in md.items()} for p, md in panel_qid_success.items()
        },
        "cell_hits_3x3": {
            f"{k[0]}_{k[1]}": {m: f"{cell_hits[k][m]}/{cell_n[k][m]}" for m in MODES}
            for k in sorted(cell_hits)
        },
        "representative_formal_a_4096_middle_0": rep_rows,
        "timeout_controls": tctrl_deltas,
        "dev_32k_real_timeouts": dev_32k,
        "hqq_substring_gold_hits_count": len(hqq_substring_hits),
        "hqq_substring_gold_hits": hqq_substring_hits[:10],
        "hqq_output_analysis": {m: dict(c) for m, c in hqq_output_analysis.items()},
        "hqq_sample_outputs": dict(hqq_sample_outputs),
        "bf16_wrong_analysis": {m: dict(c) for m, c in bf16_wrong_analysis.items()},
    }
    with args.out.open("x", encoding="utf-8") as output:
        output.write(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
    print(
        json.dumps(
            {
                "seal_count": summary["seal_count"],
                "seal_all_ok": summary["seal_all_ok"],
                "ruler_count": summary["ruler_count"],
                "ruler_all_ok": summary["ruler_all_ok"],
                "unique_seeds_108": summary["unique_seeds_108"],
                "unique_docs_108": summary["unique_docs_108"],
                "depth_bands_ok": summary["depth_bands_ok"],
                "req_errors_count": summary["req_errors_count"],
                "slot_balance_all_exact": summary["slot_balance_all_exact"],
                "williams_carryover_all_exact": summary["williams_carryover_all_exact"],
                "hqq_substring_gold_hits_count": summary["hqq_substring_gold_hits_count"],
                "timeout_controls": summary["timeout_controls"],
                "dev_32k_real_timeouts": summary["dev_32k_real_timeouts"],
            },
            indent=2,
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()

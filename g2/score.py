"""Offline scoring. Join sealed gold to public requests only after service termination."""

import argparse
from array import array
from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path
from statistics import median

from transformers import AutoTokenizer
from common import (
    MODES,
    PREFIX,
    SENTENCE,
    materialize,
    parse_answer,
    render,
    retrieve,
    sha,
    token_span,
    write_json,
)

from common import MODEL_DIR as MODEL, RUN_ROOT as ROOT, verify_tokenizer

CONTRASTS = [
    ("bm25_bf16", "full_bf16"),
    ("bm25_hqq4", "full_hqq4"),
    ("full_hqq4", "full_bf16"),
    ("bm25_hqq4", "bm25_bf16"),
]


def read(path):
    return json.loads(path.read_text())


def lines(path):
    return [json.loads(s) for s in path.read_text().splitlines()]


def save_csv(path, rows):
    with path.open("x", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def verify_doc(tok, pub, g):
    doc = pub["document"]
    lo, hi = g["evidence_chars"]
    hits = [m for m in SENTENCE.finditer(doc) if m.group(1) == g["key"]]
    assert len(hits) == 1 and hits[0].span() == (lo, hi) and hits[0].group(2) == g["answer"]
    assert doc.count(g["answer"]) == 1 and sha(doc) == g["document_sha256"]
    assert len(g["distractor_lines"]) == g["haystack_records"] and g["key"] in pub["query"]
    enc = tok(render(doc, pub["query"]), return_offsets_mapping=True)
    assert len(enc.input_ids) == g["full_input_tokens"]
    assert (
        token_span(enc.offset_mapping, lo + len(PREFIX), hi + len(PREFIX))
        == g["evidence_tokens_full"]
    )


def score_one(cfg, tok, pub, g, x, baseline):
    doc, query = pub["document"], pub["query"]
    mode = x["mode"]
    raw_spans = x["spans"]
    ranked, size = retrieve(doc, query, cfg) if mode.startswith("bm25") else ([(0, len(doc))], 0)
    # Reapply the public chunk budget, verifying the exact input and ordered spans.
    while True:
        context, spans = materialize(doc, ranked)
        prompt = render(context, query)
        enc = tok(prompt, return_offsets_mapping=True)
        if (
            not mode.startswith("bm25")
            or len(enc.input_ids) <= cfg["retrieval_input_cap"]
            or len(ranked) == 1
        ):
            break
        ranked = ranked[:-1]
    assert size == x["new_index_chunks"] and spans == raw_spans
    assert len(enc.input_ids) == x["input_tokens"] and sha(prompt) == x["prompt_sha256"]
    assert hashlib.sha256(array("I", enc.input_ids).tobytes()).hexdigest() == x["ids_sha256"]
    lo, hi = g["evidence_chars"]
    pos = len(PREFIX)
    gs = None
    for a, b in spans:
        if a <= lo and hi <= b:
            assert prompt[pos + lo - a : pos + hi - a] == doc[lo:hi]
            gs = token_span(enc.offset_mapping, pos + lo - a, pos + hi - a)
        pos += b - a + 1
    assert x["cache_class"] == ("DynamicCache" if mode.endswith("bf16") else "QuantizedCache")
    assert x["initial_lengths"] == [0] * 28 and x["active_before"] == x["active_after"] == 0
    assert (
        x["baseline_allocated"] == x["post_allocated"] == baseline
        and x["cleanup_ok"]
        and x["block_clean"]
    )
    assert (
        x["ac_end"] == x["admission"]["ac"] == "1"
        and cfg["temperature_C"][0] <= x["admission"]["temperature_C"] <= cfg["temperature_C"][1]
    )
    status = x["status"]
    assert (x["input_tokens"] + cfg["max_new_tokens"] > x["cap"]) == (status == "context_overflow")
    assert x["tokens_sent"] in (0, x["input_tokens"]) and (
        status != "context_overflow" or x["tokens_sent"] == 0
    )
    assert (
        x["right_censored"] == (status == "timeout")
        and len(x["output_ids"]) <= cfg["max_new_tokens"]
    )
    if mode.endswith("hqq4") and "prefill_end" in x["marks"]:
        assert x["packing"] == "4bit_u8" and x["packed_prefix_tokens"] == x["input_tokens"]
    end = x["client_observed"]
    ready = x["marks"]["reply_ready"]
    start = x["start"]
    assert end >= start and x["marks"]["cleaned"] >= x["marks"]["drained"] >= end
    if status in ("complete", "late"):
        assert x["usable_delivery"] == end and start <= ready <= end
        assert (end - start <= cfg["deadline_ns"]) == (status == "complete")
        assert tok.decode(x["output_ids"], skip_special_tokens=True) == x["output_text"]
        assert parse_answer(x["output_text"]) == x["parsed"]
    else:
        assert x["usable_delivery"] is None
    success = status == "complete" and x["parsed"] == g["answer"]
    category = status
    if status == "complete":
        category = (
            "on_time_correct"
            if success
            else ("on_time_invalid" if x["parsed"] is None else "on_time_wrong")
        )
    arm = (
        "main"
        if g["target"] in cfg["main_lengths"]
        else "policy_overflow"
        if g["target"] == cfg["policy_overflow_length"]
        else "capacity_extension"
    )
    m = x["marks"]
    row = {
        "qid": g["id"],
        "panel": g["split"],
        "arm": arm,
        "target": g["target"],
        "position": g["position"],
        "rep": g["rep"],
        "depth": g["actual_depth"],
        "mode": mode,
        "block": x["block"],
        "slot": x["slot"],
        "document_tokens": g["document_tokens_rendered"],
        "source_input_tokens": g["full_input_tokens"],
        "input_tokens": x["input_tokens"],
        "tokens_sent": x["tokens_sent"],
        "cap": x["cap"],
        "new_index_chunks": size,
        "rendered_evidence_tokens": gs,
        "retained_in_render": gs is not None,
        "retained_in_sent": (gs is not None) if x["tokens_sent"] else None,
        "answer": g["answer"],
        "parsed": x["parsed"],
        "category": category,
        "success": success,
        "censored": x["right_censored"],
        "delivery_ms": (end - start) / 1e6 if x["usable_delivery"] else None,
        "client_observed_ms": (end - start) / 1e6,
        "first_token_ms": (m["first_token"] - start) / 1e6 if "first_token" in m else None,
        "peak_allocated_MiB": x["peak_allocated"] / 2**20,
        "cache_serial": x["cache_serial"],
        "reclaimed_delta_bytes": x["post_allocated"] - baseline,
        "temperature_start_C": x["admission"]["temperature_C"],
    }
    return row


def aggregate(rows):
    summaries = []
    pairs = []
    groups = defaultdict(list)
    for x in rows:
        for group in [
            "all_assigned",
            x["arm"],
            x["arm"] + "/" + x["panel"],
            "length/" + str(x["target"]),
            "cell/" + str(x["target"]) + "/" + x["position"],
            "panel-cell/" + x["panel"] + "/" + str(x["target"]) + "/" + x["position"],
        ]:
            groups[group].append(x)
    for group, subset in groups.items():
        bymode = {m: {x["qid"]: x for x in subset if x["mode"] == m} for m in MODES}
        for mode, obs in bymode.items():
            flat = list(obs.values())
            n = len(flat)
            hits = sum(x["success"] for x in flat)
            counts = Counter(x["category"] for x in flat)
            times = [x["delivery_ms"] for x in flat if x["delivery_ms"] is not None]
            rec = {
                "group": group,
                "mode": mode,
                "n": n,
                "hits": hits,
                "rate": hits / n,
                "median_delivered_ms": median(times) if times else None,
            }
            for cat in (
                "on_time_correct",
                "on_time_wrong",
                "on_time_invalid",
                "timeout",
                "late",
                "context_overflow",
                "oom",
                "runtime_error",
            ):
                rec[cat] = counts[cat]
            assert sum(counts.values()) == n and sum(rec[k] for k in counts) == n
            for cat in ("on_time_correct", "on_time_wrong", "on_time_invalid"):
                for kept in [True, False]:
                    rec[cat + ("_kept" if kept else "_missing")] = sum(
                        x["category"] == cat and x["retained_in_sent"] is kept for x in flat
                    )
            summaries.append(rec)
        for a, b in CONTRASTS:
            aa, bb = bymode[a], bymode[b]
            assert aa.keys() == bb.keys()
            wins = sum(aa[q]["success"] and not bb[q]["success"] for q in aa)
            loss = sum(bb[q]["success"] and not aa[q]["success"] for q in aa)
            pairs.append(
                {
                    "group": group,
                    "a": a,
                    "b": b,
                    "n_pairs": len(aa),
                    "a_only": wins,
                    "b_only": loss,
                    "delta_pp": 100 * (wins - loss) / len(aa),
                }
            )
    return summaries, pairs


def score(out):
    cfg = read(ROOT / "frozen.json")
    design = ROOT / "formal-design"
    run = ROOT / "formal-01"
    assert all(
        hashlib.sha256(Path(f).read_bytes()).hexdigest() == h
        for f, h in read(ROOT / "formal-seal.json").items()
    )
    verify_tokenizer(MODEL)
    tok = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    gold = {x["id"]: x for x in lines(design / "gold.jsonl")}
    public = {x["id"]: x for x in lines(design / "public.jsonl")}
    schedule = read(design / "schedule.json")
    end = read(run / "end.json")
    assert set(public) == set(gold) == {b["qid"] for b in schedule} and len(gold) == len(schedule)
    assert (
        end["requests"] == len(schedule) * 4
        and len(list(run.glob("[0-9]*.json"))) == end["requests"]
    )
    assert end["active_requests"] == 0 and end["baseline"] == end["final_allocated"]
    development = lines(ROOT / "dev-design/gold.jsonl")
    for key in ("seed", "document_sha256"):
        values = [x[key] for x in list(gold.values()) + development]
        assert len(values) == len(set(values))
    rows = []
    rep = []
    slots = defaultdict(Counter)
    serials = set()
    for j, b in enumerate(schedule):
        q = b["qid"]
        g = gold[q]
        verify_doc(tok, public[q], g)
        assert len(set(b["modes"])) == 4
        bounds = cfg["depths"][g["split"]][["front", "middle", "back"].index(g["position"])]
        assert bounds[0] <= g["actual_depth"] <= bounds[1]
        for k, mode in enumerate(b["modes"]):
            x = read(run / f"{j:03d}-{k}-{mode}.json")
            assert (q, mode, j, k, b["cap"]) == (
                x["qid"],
                x["mode"],
                x["block"],
                x["slot"],
                x["cap"],
            )
            assert x["cache_serial"] not in serials
            serials.add(x["cache_serial"])
            slots[g["split"], g["target"], g["position"], mode][k] += 1
            row = score_one(cfg, tok, public[q], g, x, end["baseline"])
            rows.append(row)
            if q == cfg["predeclared_representative"]:
                m = x["marks"]
                marks = [
                    x["start"],
                    m["cache_created"],
                    m["index_retrieval_end"],
                    m["tokenized"],
                    m.get("input_on_gpu"),
                    m.get("first_token"),
                    x["client_observed"],
                ]
                rec = {
                    "qid": q,
                    "mode": mode,
                    "status": x["status"],
                    "total_observed_ms": row["client_observed_ms"],
                }
                labels = [
                    "admission_cache",
                    "dynamic_index_retrieval",
                    "assembly_tokenization",
                    "transfer",
                    "prefill_to_first_token",
                    "remaining_decode_parse_delivery",
                ]
                for label, left, right in zip(labels, marks, marks[1:]):
                    rec[label + "_ms"] = (
                        (right - left) / 1e6 if left is not None and right is not None else None
                    )
                rep.append(rec)
    assert all(c == Counter({0: 1, 1: 1, 2: 1, 3: 1}) for c in slots.values())
    sums, pairs = aggregate(rows)
    out.mkdir(parents=True, exist_ok=False)
    save_csv(out / "requests.csv", rows)
    save_csv(out / "cells.csv", sums)
    save_csv(out / "pairs.csv", pairs)
    save_csv(out / "representative-timing.csv", rep)
    write_json(
        out / "summary.json",
        {
            "assigned": len(rows),
            "unique_docs": len(gold),
            "design_manifest_verified": True,
            "all_initial_caches_empty": True,
            "cleanup_exact": len(rows),
            "g2_baseline_bytes": end["baseline"],
            "groups": [x for x in sums if not x["group"].startswith(("cell/", "panel-cell/"))],
            "paired": [
                x
                for x in pairs
                if x["group"] in ("main", "policy_overflow", "main/formal_a", "main/formal_b")
            ],
            "representative": rep,
        },
    )
    return sums


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    for row in score(p.parse_args().out):
        if row["group"] == "main":
            print(row["mode"], row["hits"], "/", row["n"])

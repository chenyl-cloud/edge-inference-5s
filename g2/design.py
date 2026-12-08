"""Use unmodified pure functions from a SHA-pinned RULER niah.py; replace only the CLI adapter."""

import argparse
import ast
import hashlib
import json
from importlib.metadata import distribution
from pathlib import Path
import random
from types import SimpleNamespace

import wonderwords
from transformers import AutoTokenizer

from common import (
    MODES,
    PREFIX,
    QUERY,
    SENTENCE,
    materialize,
    render,
    retrieve,
    sha,
    token_span,
    write_json,
)

from common import MODEL_DIR as MODEL, RULER_DIR, RUN_ROOT as ROOT, verify_tokenizer

UP = RULER_DIR / "scripts/data/synthetic/niah.py"
BANDS = ["front", "middle", "back"]


def load_generator():
    source = UP.read_bytes()
    expected = json.loads((ROOT / "ruler-source.json").read_text())["files"][
        "scripts/data/synthetic/niah.py"
    ]
    if hashlib.sha256(source).hexdigest() != expected:
        raise ValueError("RULER generator fingerprint mismatch")
    tree = ast.parse(source)
    funcs = {
        "generate_random_number",
        "generate_random_word",
        "generate_random",
        "generate_input_output",
    }
    nodes = [
        node
        for node in tree.body
        if (isinstance(node, ast.FunctionDef) and node.name in funcs)
        or (
            isinstance(node, ast.Assign)
            and any(getattr(n, "id", "") == "needle" for n in node.targets)
        )
    ]
    wordlist = json.loads((ROOT / "wordlist-sources.json").read_text())
    package = distribution("wonderwords")
    if package.version != wordlist["version"]:
        raise ValueError(f"Expected wonderwords {wordlist['version']}, got {package.version}")
    for name, digest in wordlist["files"].items():
        if hashlib.sha256(package.locate_file(name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Wordlist asset digest mismatch: {name}")

    get = wonderwords.random_word._get_words_from_text_file
    nouns, adjectives = get("nounlist.txt"), get("adjectivelist.txt")
    space = {"random": random, "words": sorted({f"{a}-{n}" for a in adjectives for n in nouns})}
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(UP), "exec"), space)
    space["haystack"] = space["needle"]
    return space


def sample(gen, tok, split, target, band, serial, cfg):
    bounds = cfg["depths"].get(split, cfg["depths"]["dev"])[band]
    for attempt in range(10000):
        seed = int(sha(f"g2-v1/{split}/{target}/{band}/{serial}/{attempt}")[:14], 16)
        gen["args"] = SimpleNamespace(
            random_seed=seed,
            num_needle_k=1,
            num_needle_v=1,
            num_needle_q=1,
            type_needle_k="words",
            type_needle_v="numbers",
            type_haystack="needle",
            template="{context}\x1e{query}",
        )
        n = max(5, (target - 60) // 23)
        # Resize by whole distractor statements; seed and the official RNG logic are preserved.
        for _ in range(6):
            random.seed(seed)
            raw, answers = gen["generate_input_output"](n)
            doc, key = raw.split("\x1e")
            query = QUERY.format(key)
            text = render(doc, query)
            num = len(tok.encode(text))
            delta = target - cfg["max_new_tokens"] - num
            if 0 <= delta <= 60:
                break
            n = max(
                2,
                n
                + (
                    max(1, round((delta - 24) * n / num))
                    if delta > 0
                    else min(-1, round((delta - 24) * n / num))
                ),
            )
        else:
            continue
        matches = list(SENTENCE.finditer(doc))
        hits = [m for m in matches if m.group(1) == key]
        if (
            len(hits) != 1
            or hits[0].group(2) != answers[0]
            or len(matches) != n + 1
            or doc.count(answers[0]) != 1
        ):
            continue
        hit = hits[0]
        if (
            split != "capacity"
            and not bounds[0] - 0.02
            <= (hit.start() + hit.end()) / (2 * len(doc))
            <= bounds[1] + 0.02
        ):
            continue
        enc = tok(text, return_offsets_mapping=True)
        offsets = enc["offset_mapping"]
        d0, d1 = token_span(offsets, len(PREFIX), len(PREFIX) + len(doc))
        span = token_span(offsets, len(PREFIX) + hit.start(), len(PREFIX) + hit.end())
        depth = ((sum(span) / 2) - d0) / (d1 - d0)
        if split != "capacity" and not bounds[0] <= depth <= bounds[1]:
            continue
        qid = f"{split}-{target}-{BANDS[band]}-{serial}"
        public = {"id": qid, "document": doc, "query": query}
        gold = {
            "id": qid,
            "split": split,
            "target": target,
            "position": BANDS[band],
            "rep": serial,
            "seed": seed,
            "candidate": attempt,
            "haystack_records": n,
            "key": key,
            "answer": answers[0],
            "document_sha256": sha(doc),
            "evidence_chars": list(hit.span()),
            "evidence_tokens_full": span,
            "document_tokens_rendered": d1 - d0,
            "full_input_tokens": num,
            "actual_depth": depth,
            "distractor_lines": [i for i, m in enumerate(matches) if m.start() != hit.start()],
        }
        return public, gold
    raise ValueError("could not fill stratum")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("phase", choices=["dev", "formal"])
    args = p.parse_args()
    cfg = json.loads(
        (Path("g2/design.json") if args.phase == "dev" else ROOT / "frozen.json").read_text()
    )
    verify_tokenizer(MODEL)
    tok = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    gen = load_generator()
    specs = []
    if args.phase == "dev":
        for size in cfg["main_lengths"]:
            specs.extend(("dev", size, b, 0) for b in range(3))
        specs.extend(("capacity", size, 1, 0) for size in cfg["dev_capacity_lengths"])
    else:
        for split in ["formal_a", "formal_b"]:
            for size in [
                *cfg["main_lengths"],
                cfg["policy_overflow_length"],
                *cfg["low_only_candidates"],
            ]:
                for b in range(3):
                    specs.extend((split, size, b, j) for j in range(cfg["n_per_formal_cell"]))
    dataset = [sample(gen, tok, *spec, cfg) for spec in specs]
    out = ROOT / (args.phase + "-design")
    out.mkdir(exist_ok=False)
    hashes = [g["document_sha256"] for _, g in dataset]
    seeds = [g["seed"] for _, g in dataset]
    if args.phase == "formal":
        dev = [json.loads(s) for s in (ROOT / "dev-design/gold.jsonl").read_text().splitlines()]
        hashes.extend(x["document_sha256"] for x in dev)
        seeds.extend(x["seed"] for x in dev)
    assert len(set(hashes)) == len(hashes) and len(set(seeds)) == len(seeds)
    for name, rows in [("public", [p for p, _ in dataset]), ("gold", [g for _, g in dataset])]:
        with (out / (name + ".jsonl")).open("x") as f:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
    if args.phase == "dev":
        candidates = []
        for k in cfg["candidate_k"]:
            kept = sent = maximum = 0
            for pub, gold in dataset:
                if gold["split"] != "dev":
                    continue
                ranked, _ = retrieve(pub["document"], pub["query"], dict(cfg, top_k=k))
                context, spans = materialize(pub["document"], ranked)
                count = len(tok.encode(render(context, pub["query"])))
                kept += any(
                    a <= gold["evidence_chars"][0] and b >= gold["evidence_chars"][1]
                    for a, b in spans
                )
                sent += count
                maximum = max(maximum, count)
            candidates.append(
                {"top_k": k, "retained": kept, "input_token_sum": sent, "max_input": maximum}
            )
        write_json(out / "calibration.json", candidates)
    # Williams rows balance position and preceding treatment over four docs in each formal cell.
    random.Random(cfg["order_seed"]).shuffle(dataset)
    blocks = []
    for pub, g in dataset:
        slot = g["rep"] if args.phase == "formal" else len(blocks) % 4
        if args.phase == "dev" and g["split"] == "capacity":
            cap = max(cfg["dev_capacity_lengths"])
        elif g["target"] in cfg.get("low_only_candidates", []):
            cap = g["target"]
        else:
            cap = cfg["common_cap"]
        blocks.append(
            {"qid": pub["id"], "cap": cap, "modes": [MODES[(i + slot) % 4] for i in (0, 1, 3, 2)]}
        )
    write_json(out / "schedule.json", blocks)
    print(args.phase, len(dataset), "documents", len(blocks) * 4, "assigned requests", flush=True)


if __name__ == "__main__":
    main()

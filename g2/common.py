import hashlib
import json
import math
import os
import re
from collections import Counter
from pathlib import Path

RUN_ROOT = Path(os.environ.get("EDGE_RUN_ROOT", "runs/G2-20261208"))
MODEL_DIR = Path(os.environ.get("EDGE_MODEL_DIR", ".cache/model"))
RULER_DIR = Path(os.environ.get("EDGE_RULER_DIR", ".cache/ruler-g2"))
TOKENIZER_FILES = ("config.json", "tokenizer.json", "tokenizer_config.json")

MODES = ["full_bf16", "full_hqq4", "bm25_bf16", "bm25_hqq4"]
SENTENCE = re.compile(r"One of the special magic numbers for (.+?) is: (\d{7})\.")
QUERY = "What is the special magic number for {}?"
PREFIX = "Find the requested seven-digit number in the records below.\n\n"
SUFFIX = "\n\nQuestion: {}\nAnswer with only the seven-digit number.\nAnswer:"


def verify_tokenizer(model_dir):
    """Check the tokenizer and model configuration against the recorded snapshot."""
    expected = json.loads(Path("g1/config.json").read_text())["model_files_sha256"]
    for name in TOKENIZER_FILES:
        actual = hashlib.sha256((model_dir / name).read_bytes()).hexdigest()
        if actual != expected[name]:
            raise ValueError(f"Tokenizer asset digest mismatch: {name}")


def sha(text):
    return hashlib.sha256(text.encode()).hexdigest()


def render(document, query):
    return PREFIX + document + SUFFIX.format(query)


def words(s):
    return re.findall(r"[a-z0-9]+", s.lower())


def retrieve(document, query, cfg):
    # Build all term frequencies and document frequencies anew for this request.
    lines = list(re.finditer(r"[^\n]+", document))
    groups = []
    stride = cfg["chunk_lines"] - cfg["overlap_lines"]
    for i in range(0, len(lines), stride):
        last = min(i + cfg["chunk_lines"], len(lines))
        a, b = lines[i].start(), lines[last - 1].end()
        terms = words(document[a:b])
        groups.append((a, b, Counter(terms), len(terms)))
        if last == len(lines):
            break
    df = Counter(term for _, _, counts, _ in groups for term in counts)
    mean = sum(g[3] for g in groups) / len(groups)
    k1, b = cfg["bm25_k1"], cfg["bm25_b"]
    query_terms = set(words(query))

    def score(group):
        _, _, freq, size = group
        norm = k1 * (1 - b + b * size / mean)
        return sum(
            math.log1p((len(groups) - df[t] + 0.5) / (df[t] + 0.5))
            * (k1 + 1)
            * freq[t]
            / (freq[t] + norm)
            for t in sorted(query_terms)
            if t in freq
        )

    ranking = sorted(range(len(groups)), key=lambda i: (-score(groups[i]), i))
    chosen = ranking[: cfg["top_k"]]
    return [(groups[i][0], groups[i][1]) for i in chosen], len(groups)


def materialize(document, ranked):
    spans = []
    for a, b in sorted(ranked):
        if spans and a <= spans[-1][1]:
            spans[-1][1] = max(b, spans[-1][1])
        else:
            spans.append([a, b])
    return "\n".join(document[a:b] for a, b in spans), spans


def parse_answer(text):
    matched = re.fullmatch(r"\s*([0-9]{7})[.!]?\s*", text)
    return matched.group(1) if matched else None


def complete_line(text):
    # Only terminate on a complete response, including a terminator or EOS/budget.
    return bool(re.search(r"\S[^\n]*\n", text.lstrip()) or re.fullmatch(r"\s*\d{7}[.!]\s*", text))


def token_span(offsets, a, b):
    found = [i for i, (x, y) in enumerate(offsets) if y > a and x < b and x < y]
    if not found:
        raise ValueError("empty evidence token span")
    return [found[0], found[-1] + 1]


def write_json(path, data):
    with path.open("x", encoding="utf8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
        f.write("\n")

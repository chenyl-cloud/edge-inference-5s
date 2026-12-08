# Edge Inference under a Five-Second Deadline

[简体中文](README.zh-CN.md) · [Methods](docs/methods.md) · [Results](docs/results.md) · [Reproduction](docs/reproduction.md) · [Data dictionary](docs/data-dictionary.md)

This research artifact compares full-context reading and per-request BM25 retrieval with two key–value (KV) cache implementations on an 8 GB RTX 5060 Laptop GPU. Each configuration uses the same DeepSeek-R1-Distill-Qwen-1.5B checkpoint, BF16 weights, and greedy decoding. The primary endpoint is the fraction of assigned requests for which a complete, correct answer reaches the local client within five seconds.

## Primary results

| Input strategy | BF16 KV cache | HQQ INT4 KV cache |
|---|---:|---:|
| Full context | 17/72 (23.6%) | 0/72 (0.0%) |
| Dynamic BM25 retrieval | 62/72 (86.1%) | 0/72 (0.0%) |

Each of the 72 primary documents was run with all four configurations under a shared 4,096-token budget. In the BF16 comparison, BM25 alone answered 47 documents correctly and full context alone answered two, a paired difference of 62.5 percentage points. An additional 24 documents tested the admission limit. The archive covers 384 formal assignments, including 48 recorded admission rejections. [Full benchmark report](runs/G2-20261208/REPORT.md)

![On-time correct responses by input budget, evidence position, and configuration](runs/G2-20261208/on-time.png)

The hardware characterization measured 112.00 MiB of persistent BF16 KV storage and 31.58 MiB for HQQ INT4 at a shared KV length of 4,096 tokens. This study covers one model, one GPU, and a synthetic retrieval task derived from NVIDIA RULER. [GPU cache-path report](runs/G1-20261208/REPORT.md) · [Interpretation and limits](docs/results.md)

## Reproduce the archived analysis

From the repository root on Linux or WSL with Python 3.10.

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements/cpu.txt
python -B scripts/fetch_model.py --tokenizer-only
python -B g2/fetch_source.py
python -B scripts/reproduce.py --regenerate-design
```

The CPU workflow verifies the release manifest, reconstructs the cache-path checks, regenerates the 108 synthetic inputs and schedules, and recomputes the six benchmark outputs. It also runs an independent implementation against all 384 formal records. New GPU measurements require the full checkpoint and the documented hardware and software environment. [Detailed commands and expected outputs](docs/reproduction.md)

## Repository contents

| Directory | Contents |
|---|---|
| [g1/](g1/) | GPU cache-path probes, tracing, and offline evidence verification |
| [g2/](g2/) | Corpus generation, paired experiment, scoring, telemetry, and figure generation |
| [runs/](runs/) | Primary measurement records, synthetic documents and answers, and analysis tables |
| [validation/](validation/) | Independent verification code, replay records, and numerical diagnostics |
| [docs/](docs/) | Scientific methods, interpretation, operating instructions, and source provenance |


## Verification coverage

The automated CPU replay rebuilds the benchmark design and scoring from archived measurements. New measurements use the corresponding GPU, CUDA software, and power settings in the reproduction guide. [Reproduction](docs/reproduction.md)

## Citation and reuse

Cite the [exact release](https://github.com/chenyl-cloud/edge-inference-5s/releases/tag/v1.0.1) using the [citation metadata](CITATION.cff). See the [software and research artifact notices](NOTICE.md) for source attribution and applicable licenses.

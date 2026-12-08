# Benchmark evidence index

The release contains every assigned request and outcome from the development and formal schedules. The model service reads the public documents, queries, and schedule. Gold answers and evidence locations are used by the offline scorer.

| Record | Contents |
|---|---|
| [Development design](dev-design/) and [development runs](dev-01/) | Calibration documents, capacity probes, test output, timeout controls, and isolated GPU records. |
| [Frozen configuration](frozen.json) and [formal design manifest](formal-seal.json) | Selected retrieval parameters, generation budget, paired assignment rules, and release fingerprints. |
| [Formal design](formal-design/) and [formal journals](formal-01/) | Public inputs, separate gold labels, the fixed schedule, all 384 request records, and raw GPU telemetry. |
| [Derived results](scored/) | Assignment scores, stratum summaries, paired differences, representative timings, and thermal logs. |
| [Independent validation outputs](../../validation/records/) | The audit of the entire formal experiment and GPU replay and quantization-probe results. |

From the repository root, prepare the pinned CPU environment and tokenizer described in the reproduction guide. The following commands regenerate the six benchmark analysis files in a new directory.

```bash
sha256sum --quiet -c runs/G2-20261208/SHA256SUMS
mkdir -p outputs
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
python -B g2/score.py outputs/frozen-scored
python -B g2/telemetry.py outputs/frozen-scored/blocks.csv
for name in requests.csv cells.csv pairs.csv representative-timing.csv summary.json blocks.csv; do
  cmp "outputs/frozen-scored/$name" "runs/G2-20261208/scored/$name" || exit 1
done
```

Structured records retain the observed result, the deadline and stage timestamps, the per-request cache state, and the GPU allocation counters. The independent recount uses the assignment schedule and separately parses the output and checks the full denominator. The benchmark report describes the range of the conclusions and the treatment of censored responses. [Benchmark report](REPORT.md) · [One-command reconstruction](../../docs/reproduction.md) · [Field reference](../../docs/data-dictionary.md)

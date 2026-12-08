# Hardware evidence index

The source instruments two GPU KV cache paths at the same prompt and boundary length. The archived evidence can be verified on a CPU using the Python standard library. Run from the repository root.

```bash
sha256sum --quiet -c runs/G1-20261208/SHA256SUMS
python3 -B g1/verify.py runs/G1-20261208 | cmp - runs/G1-20261208/checks.json
mkdir -p outputs
python3 -B validation/compare_hardware_replay.py --out outputs/hardware-replay-comparison.json
cmp outputs/hardware-replay-comparison.json validation/records/hardware-replay-comparison.json
```

| Record | Contents |
|---|---|
| [Uninstrumented pair](plain-01/) | Input, instantiated configuration, model residency, prefill and boundary cache snapshots, raw output, and external telemetry for both precisions. |
| [Traced pair](trace-01/) | The same cache-path evidence plus compressed operator-dispatch records and per-layer CUDA events. |
| [Session environment](environment.json) | Host platform, GPU selection, memory, compute capability, driver, and Python version. |
| [Checkpoint files](model-sources.json) | SHA-256, source revision, size, and upstream digest for the seven assets. |
| [Backend build](backend-build.json) | Exact version and selected source fingerprints for frameworks in the measured environment. |
| [Experiment dependencies](requirements-linux-py310.txt) | Pinned package versions for the original GPU environment. |
| [Independent replay records](../../validation/records/hardware-replay/) | A separate uninstrumented and traced GPU replay, with launch metadata and original numerical evidence. |

A new hardware replay follows the main reproduction guide. Device pointer values and timings depend on the process and platform. Check the configuration, recorded evidence scope, and matched input digests before comparing. [Reproduction guide](../../docs/reproduction.md) · [Hardware report](REPORT.md)

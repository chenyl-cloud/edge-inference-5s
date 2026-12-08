# GPU cache-path characterization

Both cache implementations completed real model forwards and greedy decoding on an RTX 5060 Laptop GPU at a common cache length of 4,096 tokens. The traced runs recorded both BF16 K/V storage and HQQ INT4 packing, residency, unpacking, and use in all 28 layers. The experiments ran on December 8, 2026.

## Matched conditions

DeepSeek-R1-Distill-Qwen-1.5B was loaded with BF16 weights from the same pinned revision for every run. The tokenizer encodes a fixed probe sentence. Its token IDs are repeated to a length of 4,092 and processed at batch size one. The model emits four greedy tokens, then performs a final forward pass to ingest the last emitted token and reach 4,096 cached tokens. The four recorded input digests agree. [Fixed configuration](../../g1/config.json) · [Checkpoint assets](model-sources.json)

The environment was Ubuntu 22.04.5 on WSL2 with an RTX 5060 Laptop GPU, 8,151 MiB of reported device memory, driver 616.56, and compute capability 12.0. Software versions were PyTorch 2.8.0+cu128, Transformers 4.57.6, and HQQ 0.2.8.post1. Each run used AC power and the Windows Balanced power plan. Device-level telemetry was sampled at a nominal cadence of 200 ms. [Environment](environment.json) · [Power setting](power-mode.json) · [Backend fingerprints](backend-build.json)

## Observations

Each combination of cache implementation and instrumentation ran in a separate process. Storage values below sum each distinct non-empty underlying allocation at the final uninstrumented snapshot. The traced pair reproduced the same storage totals and corresponding output IDs.

| At 4,096 cached tokens | BF16 DynamicCache | HQQ INT4 QuantizedCache |
|---|---:|---:|
| Verified layers | 28/28 | 28/28 |
| Persistent KV storage | 117,440,512 B (112.00 MiB) | 33,112,576 B (31.58 MiB) |
| Peak live bytes allocated by PyTorch, including model | 3,769.95 MiB | 3,689.20 MiB |
| Peak PyTorch reservation | 3,880 MiB | 3,794 MiB |
| Maximum sampled device memory | 4,016 MiB | 3,930 MiB |

Each BF16 layer stores separate K and V tensors of shape `[1, 2, 4096, 128]`. The HQQ configuration packs two four-bit values into a byte with group size 64, key and value quantization axes of 1, and a BF16 residual limit of 128. The allocation comprises 29,331,456 bytes of packed data, 1,833,216 bytes each of scales and zeros, and 114,688 bytes of BF16 residuals. The first 4,092 positions use packed storage and the four most recent positions use BF16. The combined persistent KV storage is 71.8% lower in the HQQ path at this length. [BF16 snapshot](plain-01/bf16/boundary-cache.json) · [HQQ snapshot](plain-01/hqq4/boundary-cache.json) · [Recomputed totals](checks.json)

## GPU execution evidence

1. All named model tensors and non-empty cache tensors were on CUDA device 0. CUDA pointer attributes classified the addresses as ordinary device allocations with memory type 2 and managed status 0. Both cache paths used per-layer tensor storage with framework offloading disabled. [BF16 residency](trace-01/bf16/model-residency.json) · [HQQ residency](trace-01/hqq4/model-residency.json)
2. During prefill, the HQQ path performed 56 packing shifts for 28 K and 28 V tensors. Across the four single-token forwards it performed 224 unpacking shifts on GPU uint8 input. Both paths called scaled dot-product attention 140 times with BF16 Q, K, and V at sequence lengths from 4,092 to 4,096. The low precision applies to persistent cache storage, with GPU dequantization to BF16 before attention. [BF16 dispatch](trace-01/bf16/dispatch.jsonl.gz) · [HQQ dispatch](trace-01/hqq4/dispatch.jsonl.gz)
3. CUDA events enclose per-layer cache updates and attention calls, with separate quantization and dequantization events where applicable. The HQQ optimization path included 775 CUDA scalar truth checks. Their presence is relevant to host–device synchronization and the full request cost. [BF16 device events](trace-01/bf16/cuda-events.json) · [HQQ device events](trace-01/hqq4/cuda-events.json)

CUPTI preflight returned `CUPTI_ERROR_INVALID_DEVICE`, so the evidence is based on PyTorch dispatch, the CUDA Driver API, and CUDA events. WSL driver-level physical page migration is outside the instrumentation. Sampled device telemetry includes transient outliers, and event intervals may include gaps between host submissions. The probe measures storage and execution at a fixed length. The separately designed benchmark measures five-second answer accuracy. [Preflight record](runtime-preflight.log) · [Hardware verification instructions](REPRODUCE.md) · [Timed benchmark](../G2-20261208/REPORT.md)

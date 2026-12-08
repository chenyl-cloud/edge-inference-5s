# Five-second paired retrieval benchmark

The benchmark evaluated 96 independently generated documents on an 8,151 MiB RTX 5060 Laptop GPU. Each document was assigned to full-context and dynamic BM25 reading with each of two KV cache formats. The checkpoint, BF16 model weights, tokenizer, batch size, and greedy decoder were held fixed. The primary analysis uses the 72 documents within the joint deployment budget. An additional 24 documents test admission beyond that budget. [Experimental methods](../../docs/methods.md) · [Full assignment schedule](formal-design/schedule.json)

## Primary outcomes

| Input and cache | On-time correct / assigned | On-time wrong | On-time invalid | Median delivery (ms) | P95 delivery (ms) |
|---|---:|---:|---:|---:|---:|
| Full context, BF16 | 17/72 (23.6%) | 55 | 0 | 371.4 | 627.3 |
| Full context, HQQ INT4 | 0/72 (0.0%) | 10 | 62 | 921.4 | 1,246.7 |
| Dynamic BM25, BF16 | 62/72 (86.1%) | 10 | 0 | 197.1 | 225.4 |
| Dynamic BM25, HQQ INT4 | 0/72 (0.0%) | 3 | 69 | 873.0 | 993.8 |

All 288 primary requests delivered complete outputs within the deadline and retained the annotated evidence span in the GPU input. The outcome distinction concerns answer correctness and format. With BF16 KV, BM25 alone was correct on 47 documents and full context alone was correct on two. The paired difference was 62.5 percentage points. The corresponding counts were 33 versus 7 in panel A and 29 versus 10 in panel B, each with 36 documents. Holding the input strategy fixed, BF16 yielded 17 more correct full-context responses and 62 more correct BM25 responses than HQQ INT4. [Assignment-level scores](scored/requests.csv) · [Matched contrasts](scored/pairs.csv)

Delivery P95 is the 69th observation after sorting 72 completed requests within each configuration. Output throughput divides emitted token count by the sum of client-observed request durations, including dynamic retrieval and invalid responses.

| Configuration | Output tokens | Output tokens/s |
|---|---:|---:|
| Full context, BF16 | 648 | 21.5 |
| Full context, HQQ INT4 | 966 | 14.2 |
| Dynamic BM25, BF16 | 648 | 45.2 |
| Dynamic BM25, HQQ INT4 | 1,492 | 25.3 |

### Length and evidence position

Each cell contains eight documents pooled across the two independently generated panels. All cells use the full assignment count. [Cell-level counts](scored/cells.csv) · [Paired differences by cell](scored/pairs.csv)

| Token target | Evidence | Full BF16 | Full HQQ INT4 | BM25 BF16 | BM25 HQQ INT4 | BF16 retrieval difference (pp) |
|---:|---|---:|---:|---:|---:|---:|
| 1,024 | Early | 1/8 | 0/8 | 7/8 | 0/8 | +75.0 |
| 1,024 | Middle | 2/8 | 0/8 | 5/8 | 0/8 | +37.5 |
| 1,024 | Late | 1/8 | 0/8 | 6/8 | 0/8 | +62.5 |
| 2,048 | Early | 2/8 | 0/8 | 8/8 | 0/8 | +75.0 |
| 2,048 | Middle | 2/8 | 0/8 | 8/8 | 0/8 | +75.0 |
| 2,048 | Late | 5/8 | 0/8 | 7/8 | 0/8 | +25.0 |
| 4,096 | Early | 2/8 | 0/8 | 6/8 | 0/8 | +50.0 |
| 4,096 | Middle | 1/8 | 0/8 | 8/8 | 0/8 | +87.5 |
| 4,096 | Late | 1/8 | 0/8 | 7/8 | 0/8 | +75.0 |

![On-time correct counts in each primary length-by-position cell](on-time.png)

## Admission stress and capacity probes

The shared deployment budget is 4,096 tokens including 24 reserved output tokens. Rendered full inputs span 941–968, 1,987–2,008, and 4,034–4,058 tokens across the three primary targets. BM25 inputs on those targets span 117–128 tokens. Full inputs at the 4,608 target span 4,546–4,573 tokens, so the client observed 24 rejections with zero GPU input under each full-context precision. Both retrieval paths retained the annotated evidence in the 24 stress documents. BM25 BF16 returned 21/24 correct and three wrong. BM25 HQQ INT4 returned zero correct, three wrong, and 21 invalid outputs. Across all 96 assignments per mode, correct counts were 17, 0, 83, and 0 in the order shown above. The 48 admission rejections are included. There were zero formal timeouts, late completions, out-of-memory events, or other runtime errors. [Full-denominator counts](scored/summary.json)

Development included separate capacity probes with a shared diagnostic budget of 32,768 tokens. At 8,135 input tokens, BF16 and HQQ completed in 1.206 and 2.106 seconds. At 16,320 tokens they completed in 2.606 and 3.390 seconds. At 32,706 tokens both reached the deadline, and their completion times were right-censored. The tested grid did not locate a region where only HQQ finished within five seconds. The deployment admission stress group and the capacity probes characterize distinct limits. The physical out-of-memory boundary was not reached. [Development probes](dev-summary.json)

## Timing, cache recovery, and device conditions

The service builds the BM25 index anew for each request and loads the public document and query. Gold records are joined offline. Each assignment begins with a fresh 28-layer zero-length cache. Live allocation returned to exactly 3,562,696,192 bytes after every formal request, and the active-request count ended at zero. The two deliberate deadline controls held active cache allocations of 1,606,144 bytes and 459,264 bytes over baseline at cancellation and returned to baseline after draining. [Timeout controls](dev-01/timeout-controls.json) · [Final state](formal-01/end.json)

The last of the 336 delivered formal outputs arrived in 1.412 seconds. Wall-clock and monotonic-clock offsets drifted under WSL. Telemetry is aligned through consecutive journal write timestamps, whose single-request envelope, including out-of-band admission and cleanup, peaks at 2.351 seconds. Deadline scoring uses the within-request monotonic timestamp difference. Model loading before the benchmark took 1.749 seconds, and the four warm-ups have separate records. All 96 blocks ran on AC power with the Windows Balanced plan, and admission temperatures were 46–69 °C. The maximum recorded allocated memory was 3,770.2 MiB and the maximum sampled device usage within a block was 4,048 MiB. Some startup clock and power readings fall outside plausible operating ranges. [Warm-up](formal-01/warmup.json) · [Write clocks](formal-write-clock.json) · [Block telemetry](scored/blocks.csv) · [Raw device samples](formal-01/nvidia-smi.csv)

The prespecified representative document is `formal_a-4096-middle-0`. All times are milliseconds. The post-first-token segment includes the remaining decoding, parsing, and delivery.

| Configuration | Admission and cache | Dynamic retrieval | Assembly and tokenization | Transfer | Prefill to first token | After first token | End to end |
|---|---:|---:|---:|---:|---:|---:|---:|
| Full context, BF16 | 0.15 | 0.00 | 4.04 | 0.53 | 413.29 | 155.93 | 573.94 |
| Full context, HQQ INT4 | 0.37 | 0.00 | 4.03 | 0.52 | 818.64 | 255.89 | 1,079.44 |
| Dynamic BM25, BF16 | 0.12 | 0.84 | 0.38 | 0.39 | 30.63 | 188.96 | 221.33 |
| Dynamic BM25, HQQ INT4 | 0.52 | 0.66 | 0.41 | 0.38 | 376.90 | 247.03 | 625.89 |

This comparison is specific to the device, checkpoint, quantizer, structured retrieval task, and response format. The associated numerical probes characterize HQQ behavior on a short example. The formal benchmark compares the complete input and cache paths. [Representative stages](scored/representative-timing.csv) · [Independent validation and interpretation](../../docs/results.md) · [Reproduction](REPRODUCE.md)

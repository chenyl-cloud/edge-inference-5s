# Experimental methods

## Question and design

Under a five-second local response deadline and a single-GPU memory budget, how do the input strategy and KV cache representation change the likelihood of returning the correct answer? The study combines GPU cache-path characterization with a paired retrieval benchmark. The benchmark crosses full-context reading and per-request BM25 with BF16 and HQQ INT4 KV caches. It holds the model, BF16 weights, tokenizer, batch size of one, greedy decoder, and 24-token generation limit fixed. [Model and cache configuration](../g1/config.json) · [Benchmark configuration](../runs/G2-20261208/frozen.json)

## GPU cache-path characterization

Two uninstrumented runs and two traced runs evaluated the same prompt on an RTX 5060 Laptop GPU with 8,151 MiB of reported memory. The prompt repeats the token IDs of a fixed probe sentence to a length of 4,092. The model emits four greedy tokens. A final forward pass ingests the last emitted token to measure the cache at an exact length of 4,096. [Hardware configuration](../g1/config.json) · [Input record](../runs/G1-20261208/plain-01/bf16/input.json)

Both paths keep model tensors on CUDA and use Flash scaled dot-product attention. The baseline uses Transformers DynamicCache in BF16. The second path uses HQQ QuantizedCache with four-bit packing, key and value axes of 1, group size 64, and a BF16 residual limit of 128. The HQQ path unpacks and dequantizes stored KV to BF16 for attention on the GPU. The trace pairs per-layer CUDA pointer attributes and tensor storage metadata with operator dispatch and CUDA stream events. Distinct nonempty allocator storage is counted once. [GPU measurements and trace limits](../runs/G1-20261208/REPORT.md)

## Synthetic corpus and development

The corpus is derived from the `niah_multikey_2` generator in NVIDIA RULER. The adapter keeps the pinned generation functions and adds a single seven-digit target per unique query key, same-format distractor records, rendered-length calibration, and separate public request and gold-answer files. The tokenizer measures the evidence span after prompt assembly. The depths are indexed in the rendered document. Development documents and both formal panels have distinct seeds and document digests, with disjoint intervals for evidence depth. [Generator](../g2/design.py) · [Upstream provenance](../runs/G2-20261208/ruler-source.json)

The development set has nine evaluation cells and three additional capacity probes. BM25 uses four-line chunks with one line of overlap, original document order to resolve ties, and a maximum rendered retrieval input of 512 tokens. Both candidate values of top-`k` retained the nine development evidence spans. Top-1 was selected by its smaller total input length and fixed before the formal evaluation. The prompt and parser are shared. The parser requires one seven-digit number and permits surrounding whitespace and a final period or exclamation mark. [Development calibration](../runs/G2-20261208/dev-design/calibration.json) · [Prompt and parser](../g2/common.py)

## Formal evaluation

The primary corpus has three length targets of 1,024, 2,048, and 4,096 tokens, crossed with early, middle, and late evidence. Each of the two independent panels contributes four documents per cell, giving 72 primary documents. A further 24 documents at a target of 4,608 tokens form an admission stress group. The input budget is enforced on the actual rendered tokens plus the 24-token generation budget. Over-budget requests contribute to the denominator under `context_overflow`. [Assignment schedule](../runs/G2-20261208/formal-design/schedule.json) · [Term definitions and field schemas](data-dictionary.md)

Each document forms one block of four requests. Williams orders balance each configuration's position and its immediate predecessor within each panel, length, and evidence-position cell. The process warms the model before measurement. A new, empty KV cache is created per request, and BM25 rebuilds the document index per request. Admission requires AC power and 25–75 °C. Execution continues only after the preceding request has drained and the live CUDA allocation has returned to its baseline. The CUDA reservation pool is recorded separately. [Design file](../g2/design.json) · [Cleanup and thermal records](../runs/G2-20261208/scored/blocks.csv)

A local client starts a monotonic timer at submission and observes complete output delivery. The timed interval includes service admission to the execution thread, cache creation, dynamic indexing and retrieval, prompt assembly, tokenization, transfer to CUDA, prefill, decoding, and parsing. External power and temperature admission checks occur before submission. After a deadline cancellation, the current GPU operation is drained and live allocations are checked before accepting the next assignment. Completion time is right-censored at the deadline when cancellation occurs. [Timing implementation](../g2/engine.py) · [Timeout control records](../runs/G2-20261208/dev-01/timeout-controls.json)

## Scoring

The unit of analysis is a document. A success requires delivery by 5,000,000,000 ns, a parsable seven-digit response, and an exact match to the gold answer. The denominator comprises all assignments in the group. The primary analysis records the two directions of discordance for each comparison and reports their difference in percentage points. The tables retain rejection, timeout, late delivery, out-of-memory, runtime error, wrong answer, and invalid-format categories. Evidence retention is measured from the actual characters and token offsets of the source span. [Analysis specification](../g2/analysis-plan.md) · [Reference scoring implementation](../g2/score.py)

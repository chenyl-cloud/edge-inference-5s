# Dataset and result schemas

All relative paths below start at the repository root. `runs/G1-20261208/` contains the GPU cache-path characterization. `runs/G2-20261208/` contains the paired benchmark. Byte counts describe exact allocations. MiB uses 1,048,576 bytes. Token counts come from the pinned tokenizer.

## Corpus and assignment

| File | Unit and key fields |
|---|---|
| [Public requests](../runs/G2-20261208/formal-design/public.jsonl) | One document per JSON line, with `id`, `document`, and `query`. |
| [Gold records](../runs/G2-20261208/formal-design/gold.jsonl) | One ground truth per `id`. Includes `answer`, `key`, `seed`, `candidate`, `document_sha256`, `split`, `target`, `position`, `rep`, and `distractor_lines`. |
| [Schedule](../runs/G2-20261208/formal-design/schedule.json) | Ordered blocks. Each `qid` has the shared `cap` and its four ordered `modes`. File and slot indices are zero-based. |
| [Development design](../runs/G2-20261208/dev-design/) | Analogous files for nine calibration-oriented documents and three capacity probes. |

`evidence_chars` gives a half-open character interval in the public document. `evidence_tokens_full` gives a half-open token interval in the full rendered prompt. `actual_depth` is the center of the evidence token interval relative to the rendered document, whose length is `document_tokens_rendered`. `target` is the nominal input-plus-output budget for generation of the corpus. `full_input_tokens` is the actual tokenizer count of the full prompt. The denominator at each target follows the schedule.

## Response journals

The [formal journals](../runs/G2-20261208/formal-01/) use the filename pattern `NNN-slot-mode.json`. Mode IDs are `full_bf16`, `full_hqq4`, `bm25_bf16`, and `bm25_hqq4`. The matching [development journals](../runs/G2-20261208/dev-01/) include timeout controls and longer diagnostic prompts.

| Fields | Interpretation |
|---|---|
| `qid`, `block`, `slot`, `mode`, `cap` | Document, position in the schedule, treatment, and allowed input plus output tokens. |
| `spans`, `input_tokens`, `tokens_sent`, `new_index_chunks` | Source character intervals, tokenizer result, GPU input size, and number of chunks in the request-local index. |
| `start`, `client_observed`, `usable_delivery`, `marks` | Monotonic nanosecond timestamps, observed output delivery when available, and stage boundaries. |
| `output_ids`, `output_text`, `parsed`, `status`, `right_censored` | Raw token IDs, delivered response, parsed number when available, service outcome, and the censoring flag. |
| `baseline_allocated`, `peak_allocated`, `post_allocated`, `peak_reserved` | Device allocator information in bytes. Live allocations and the reservation pool have separate counters. |
| `initial_lengths`, `cache_serial`, `active_before`, `active_after`, `cleanup_ok` | Cache isolation and recovery evidence. |
| `admission`, `ac_end`, `actual_layer_class`, `packing` | Power and thermal conditions and observations of the instantiated cache path. |

## Derived outputs

| File | Measurement |
|---|---|
| [requests.csv](../runs/G2-20261208/scored/requests.csv) | One row per assignment. Includes `success`, `category`, `retained_in_render`, `retained_in_sent`, and response and first-token times in milliseconds. |
| [cells.csv](../runs/G2-20261208/scored/cells.csv) | Group-by-mode summaries from all assigned requests, represented by `n`, `hits`, `rate`, timing, error-type counts, and retention subcounts. |
| [pairs.csv](../runs/G2-20261208/scored/pairs.csv) | Matched-document counts `n_pairs`, `a_only`, `b_only`, and `delta_pp`. The direction is mode `a` minus mode `b`. |
| [representative-timing.csv](../runs/G2-20261208/scored/representative-timing.csv) | Stage decomposition for the predesignated formal document. |
| [blocks.csv](../runs/G2-20261208/scored/blocks.csv) | Best-effort GPU telemetry alignment using archived write timestamps. Temperature is in °C, clock in MHz, power in W, and sampled memory in MiB. |
| [summary.json](../runs/G2-20261208/scored/summary.json) | Selected counts, paired comparisons, the shared allocator baseline, and representative timing. |

`main` pools the three shorter target lengths. `policy_overflow` covers the 4,608-token targets. `all_assigned` pools both groups. A missing delivery latency or retention label indicates an unavailable observation, including requests that sent zero input to the GPU. On-time invalid and on-time wrong denote a rejection by the response parser and a valid but incorrect number, respectively.

The hardware characterization supplies per-layer `prefill-cache.json` and `boundary-cache.json`, named parameter and buffer placement in `model-residency.json`, and compressed operator records and CUDA events in the traced pairs. The GPU pointer fields are transient process addresses used to check residency and storage aliasing. [Hardware evidence index](../runs/G1-20261208/REPRODUCE.md)

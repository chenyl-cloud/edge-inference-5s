# Artifact provenance

The original hardware study and benchmark were recorded on December 8, 2026. The archived CPU outputs derive from the primary request journals and gold files. The distribution supplies a repository-level SHA-256 manifest, run-level manifests, and a formal-design manifest for the runnable release tree. [Distribution manifest](../SHA256SUMS) · [Hardware manifest](../runs/G1-20261208/SHA256SUMS) · [Benchmark manifest](../runs/G2-20261208/SHA256SUMS) · [Design manifest](../runs/G2-20261208/formal-seal.json)

The acquisition fingerprints in the raw session metadata describe the original executables. The release provides equivalent measurement and analysis implementations with configurable asset paths, explicit independent output directories, and standardized source formatting. The design manifest hashes those release implementations. The original design seal and the original archival manifests had the following SHA-256 fingerprints.

| Original record | SHA-256 |
|---|---|
| Hardware manifest | `9eae8f2396f7df7cc74ba883ed92fc44c017bb7bcb3010df983287f095f28753` |
| Benchmark manifest | `fdef652572607283acb255692b35f9fd4d534d992927fee9fab45f4b164cd745` |
| Formal-design manifest | See the machine-readable provenance record. |

The formal request journals, synthetic documents, labels, schedules, device traces, and figure are byte-identical to the original acquisition files. Recorded launch and environment metadata use repository-relative or role-based paths. The hardware check title and the benchmark summary's manifest-verification flag use release-facing terminology. These edits are listed by path and digest. Scientific results, token IDs, timestamps, and allocator counters derive from the original measured data. [Machine-readable provenance](provenance.json)

The independent validation records include both offline analyses and executed hardware replays. Release preparation retained the observation that HQQ INT4 gave zero correct answers in the formal benchmark and treated the separate 8-bit short-probe result as diagnostic. [Validation design and findings](results.md) · [Validation source and records](../validation/)

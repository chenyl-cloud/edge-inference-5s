# Reproduction guide

Commands assume the repository root and Python 3.10. The original GPU measurements used Ubuntu 22.04 on WSL2. A CPU-only environment can verify all predetermined inputs, scores, and statistical tables. New GPU measurements depend on CUDA execution, power and thermal conditions, and host scheduling.

## CPU reconstruction from a fresh checkout

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements/cpu.txt
python -m pip check
python -B scripts/fetch_model.py --tokenizer-only
python -B g2/fetch_source.py
python -B scripts/reproduce.py --regenerate-design
```

The asset commands fetch the configuration, tokenizer, license, and five RULER source files from fixed upstream revisions and verify their SHA-256 digests. The analysis then runs with Hugging Face offline. It verifies the distribution manifest and all repository-relative documentation links. The hardware recount and hardware replay comparison must match their recorded JSON byte for byte. The reference benchmark scorer must reproduce the six analysis outputs byte for byte. A second implementation recomputes all 384 request outcomes, timing summaries, comparisons, and evidence-retention counts. The design option also regenerates seven files covering all 108 synthetic documents, their answers, and both schedules.

A pre-existing asset directory may be selected with the environment variables `EDGE_MODEL_DIR` and `EDGE_RULER_DIR`. To verify the full checkpoint assets without network access, supply their directory to `scripts/fetch_model.py --check --dest PATH`. To rerun the scorer with an explicit output directory, use the benchmark evidence index. [Benchmark evidence index and individual commands](../runs/G2-20261208/REPRODUCE.md)

## Environment for new GPU measurements

Use a single visible CUDA GPU with Flash SDPA support. Matching the published settings requires an RTX 5060 Laptop GPU on WSL2 with native Windows interop, the Windows Balanced power plan, and AC power reported by WSL at `/sys/class/power_supply/AC1/online`. The benchmark admits requests between 25 and 75 °C. The dependency record fixes PyTorch 2.8.0+cu128, Transformers 4.57.6, HQQ 0.2.8.post1, and wonderwords 2.2.0.

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install --index-url https://download.pytorch.org/whl/cu128 'torch==2.8.0+cu128'
python -m pip install -r runs/G1-20261208/requirements-linux-py310.txt -r requirements/cpu.txt
python -m pip check
python -B scripts/fetch_model.py
python -B g2/fetch_source.py
export EDGE_MODEL_DIR="$PWD/.cache/model"
export CUDA_VISIBLE_DEVICES=0 HF_HUB_OFFLINE=1 PYTHONNOUSERSITE=1 TOKENIZERS_PARALLELISM=false
```

The full checkpoint is about 3.55 GB. A cached copy of the exact revision is sufficient. The launcher checks the SHA-256 digests of the seven assets, including the checkpoint. [Recorded environment](../runs/G1-20261208/environment.json) · [Model asset manifest](../runs/G1-20261208/model-sources.json)

### Repeat the hardware characterization

```bash
mkdir -p outputs
python -B g1/run_pair.py --model "$EDGE_MODEL_DIR" --out outputs/hardware-plain
python -B g1/run_pair.py --model "$EDGE_MODEL_DIR" --out outputs/hardware-trace --trace
```

Compare cache types, layer counts, operator coverage, and storage sizes. Process-specific pointer values, driver timings, and sensor samples vary between runs. [Hardware evidence and audit commands](../runs/G1-20261208/REPRODUCE.md)

### Replay frozen benchmark assignments

Use a new output directory. A single-block replay is useful before proceeding to the full frozen schedule.

```bash
python -B -u g2/run.py formal outputs/formal-spot --only-block formal_a-4096-middle-0
python -B -u g2/run.py formal outputs/formal-frozen
```

A full development-to-formal replay with the corpus regenerated from scratch uses a separate run root.

```bash
snapshot="$PWD/runs/G2-20261208"
mkdir -p outputs
export EDGE_RUN_ROOT="$(mktemp -d "$PWD/outputs/benchmark-XXXXXX")"
cp "$snapshot/ruler-source.json" "$snapshot/wordlist-sources.json" "$EDGE_RUN_ROOT/"
python -B g2/design.py dev
python -B -u g2/run.py dev "$EDGE_RUN_ROOT/dev-01"
python -B g2/freeze.py
python -B g2/design.py formal
python -B scripts/seal_design.py
python -B -u g2/run.py formal "$EDGE_RUN_ROOT/formal-01"
python -B g2/score.py "$EDGE_RUN_ROOT/scored"
python -B g2/telemetry.py "$EDGE_RUN_ROOT/scored/blocks.csv"
unset EDGE_RUN_ROOT
```

The full replay freezes its own development results and uses that run's timestamps. New timings and telemetry are expected to vary. Rebuild the archived chart from its cell table using Matplotlib 3.10.7 with `python -B g2/plot.py runs/G2-20261208/scored/cells.csv outputs/on-time.png`. [Recorded benchmark outputs](../runs/G2-20261208/scored/) · [Storage and timing interpretation](results.md)

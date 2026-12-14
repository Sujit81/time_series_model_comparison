# Benchmark harness — Timestral-209M vs Chronos-3-large

Planned functional + accuracy + performance comparison. **Chronos-3 text steering and
fine-tuning are out of scope** (see `plan.json.meta.scope_out`).

## Files

| File | Role |
|---|---|
| `plan.json` | Master plan — models, APIs, datasets, metrics, 27 test cases, phases, gotchas. Report builder reads THIS file. |
| `tracker.py` | Progress tracker (library + CLI) writing `progress.json` |
| `progress.json` | Current run state (per test×model status) |
| `report_format.md` | Report template the builder fills from `results/` + `plan.json` |
| `requirements-bench.txt` | Exact install recipe (CPU torch first) |
| `data/` | Generated + downloaded datasets (gitignored) |
| `results/` | Per-test metrics.json + raw.jsonl (gitignored) |
| `report/` | Final `report.md` |

## Setup (already done at plan time)

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -U pip
pip install torch --index-url https://download.pytorch.org/whl/cpu   # FIRST (no CUDA wheels)
pip install -r benchmark/requirements-bench.txt
pip install git+https://github.com/mistralai/timestral.git
pip install "chronos-forecasting>=3.0"
```

## Hardware caveat

No GPU on this host (8 cores, 62GB). Timestral-209M: full protocol. chronos-3-large:
runs on CPU in fp32 (~6GB); keep context ≤4096 and batch ≤8 for latency tests, accuracy
runs may use full 32,768 context. All perf tables must be labeled CPU-only.

## Tracking progress

```bash
python benchmark/tracker.py status     # % complete, counts by status
python benchmark/tracker.py report     # per-test status table
python benchmark/tracker.py phase P2_features
python benchmark/tracker.py start|done|fail|skip <test_id> <model> [args]
```

In test code:

```python
from benchmark.tracker import ProgressTracker
t = ProgressTracker("benchmark/progress.json")
with t.test("F02_univariate", "timestral_209m") as run:
    ...  # run the test
    run["metrics_file"] = "results/F02_univariate/timestral_209m/metrics.json"
```

Phases: `P0_setup → P1_smoke → P2_features → P3_accuracy → P4_perf → P5_report`
(test ids F01–F27 in `plan.json.test_cases`).

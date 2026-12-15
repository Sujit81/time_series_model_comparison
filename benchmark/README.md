# Benchmark harness — Timestral vs Chronos-3 (+ encoders + the small-model wave)

Functional + accuracy + performance comparison, extended Dec 14 to three categories:

- **Head-to-head**: Timestral-209M vs Chronos-3-large (F01–F27, R01–R05)
- **Text conditioning**: Chronos-3's text channel, 42 tests × 6 translator LLMs (TXA–TXE)
- **Encoders**: Saturn-1M (SAT01–06), TSPulse-r1 (TS01–05) — state fingerprints, not forecasts
- **Small-model wave**: 6 forecasters, 85K–151M params (SML01 domain, SML02 backtest,
  SML03 tiny text channel, SML04 footprint)

## Files

| File | Role |
|---|---|
| `plan.json` | Master plan (v2.0) — 12 models, APIs, datasets, metrics, test cases, phases, gotchas |
| `tracker.py` | Progress tracker (library + CLI) writing `progress.json` |
| `progress.json` | Current run state (per test×model status) |
| `lib.py` | Shared helpers: Timer, mase, picp, save_metrics |
| `run_domains.py` | Domain loaders (stocks, chronos_ds) — the 5-domain protocol |
| `run_p1..p4_*.py` | Head-to-head feature/perf/backtest suites |
| `run_text_tests.py` | TXA–TXE text-conditioning suite |
| `text_llm.py`, `test_text_llm.py` | OpenAI-compatible translator + offline tests |
| `capture_text_llm.py`, `gen_llm_analysis.py` | LLM I/O recorder + analysis report gen |
| `test_tiny_text.py` | SML03: chronos-3-tiny text-channel probe |
| `run_saturn.py` | SAT01–06 encoder eval (embed probe, event AUC, stats floor) |
| `run_tspulse.py` | TS01–05 TSPulse eval — reuses run_saturn helpers |
| `dump_domain_cache.py` | Writes `results/domains_cache.npz` for satellite venvs |
| `run_small.py` | SML01 per-venv domain runner (model adapters live here) |
| `run_small_backtest.py` | SML02 3-origin rolling backtest (R01 protocol) |
| `run_small_perf.py` | SML04 RSS + throughput probe |
| `requirements-bench.txt` | Main-venv install recipe (CPU torch first) |
| `data/` | Generated + downloaded datasets (gitignored) |
| `results/` | Per-test metrics.json + raw.jsonl (committed — the evidence) |
| `report/` | Final `report.md` + static HTML (`../report/index.html`) |

## Environments — four venvs, one protocol

Deps for the small models are irreconcilable in one env (exact-pin `toto-ts`,
`transformers<5`/`numpy<2`/`torch` families), so they run isolated. All runners read
`results/domains_cache.npz` instead of `datasets` — dump it once from the main venv.

```bash
# main venv — timestral + chronos (+ saturn via pip install -e /tmp/saturn)
python3 -m venv .venv && source .venv/bin/activate
pip install -r benchmark/requirements-bench.txt
pip install git+https://github.com/mistralai/timestral.git "chronos-forecasting>=3.0"
python benchmark/dump_domain_cache.py          # one-time data bridge

# .venv-small — torch 2.11.0+cpu: timessm, nanoforecast, fracast, granite-tsfm,
#               hirondel (git), h2ofm
pip install -r benchmark/requirements-small.txt

# .venv-toto — torch 2.7.0+cpu + toto-ts --no-deps + its pinned deps
pip install -r benchmark/requirements-toto.txt

# .venv-moirai — uni2ts 2.0 + torch 2.4.1 + gluonts (its own numpy<2 world)
pip install -r benchmark/requirements-moirai.txt
```

## Run the suites

```bash
source .venv/bin/activate
python benchmark/run_p1_smoke.py; python benchmark/run_p2_features.py
python benchmark/run_p3_perf.py;  python benchmark/run_p4_backtests.py
python benchmark/run_text_tests.py                     # 42-test text suite
python benchmark/run_saturn.py                         # SAT01-06
.venv-small/bin/python benchmark/run_tspulse.py        # TS01-05
.venv/bin/python benchmark/run_small.py timestral_5m chronos3_tiny chronos_bolt_tiny chronos_bolt_mini
.venv-small/bin/python benchmark/run_small.py timessm_10m timessm_2_5m nanoforecast_v05 fracast_0 hirondel_7m ttm_r2 flowstate_r1
.venv-toto/bin/python benchmark/run_small.py toto_base
.venv-moirai/bin/python benchmark/run_small.py moirai2_small
.venv-small/bin/python benchmark/run_small_backtest.py timessm_10m fracast_0   # + per venv
.venv/bin/python benchmark/test_tiny_text.py           # SML03
```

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

Phases: `P0_setup → P1_smoke → P2_features → P3_accuracy → P4_perf → P5_report
→ P6_text_llm → P7_encoders → P8_small_models → P9_firmup`
(test ids F01–F27, R01–R05, TXA–TXE, SAT01–06, TS01–05, SML01–05 in `plan.json.test_cases`).

## Known model gotchas (measured, not docs)

- **TimeSSM**: use `quantiles_denorm` + `quantile_levels` — `quantiles` is RevIN-normalized
- **NanoForecast**: config has `use_dart_norm` unknown to pkg 0.2.0 (strip it);
  `prediction_length` baked at 48; ctx must be exactly 512
- **Toto**: `num_samples` must divide `samples_per_batch`; `time_interval_seconds`
  needs (batch, variates); toto-ts 0.2.0 = Toto-1.0 arch only
- **TSPulse**: `num_input_channels=1` — multi-channel trips a scaler.inverse bug;
  near-constant windows need jitter fallback
- **TimeH2O**: gated HF repo — manual license acceptance required before download
- **Saturn**: use `pool="middle"` (CAFE's readout), not `attn`
- **ChronosBolt**: `predict` returns only the (B,9,h) quantile tensor in v3.0
- **TTM-r2**: point forecast only (`prediction_outputs`); ctx padded to exactly 512
- **FlowState**: quantiles are in `quantile_outputs` (B,9,h,1)
- **Moirai-2.0**: wrap `Moirai2Module` in `Moirai2Forecast`; predicts via gluonts
  `ListDataset`; slice `f.quantile(q)` to h
- **Hirondel**: `Forecast.quantiles` is (1,h,9) — no PyPI pkg, git install

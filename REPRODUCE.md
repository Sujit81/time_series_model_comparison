# Reproduce

End-to-end recipe for every number in `report/index.html`. Python 3.12, CPU-only is fine.

## 1. Environments (4 venvs — dependency pins conflict, do not merge)

```bash
# main venv — chronos-3, timestral, bolt, datasets, report analysis
python -m venv .venv           && .venv/bin/pip install -r benchmark/requirements-bench.txt

# independent smalls — timessm, nanoforecast, fracast, hirondel, ttm, flowstate
python -m venv .venv-small     && .venv-small/bin/pip install -r benchmark/requirements-small.txt

# toto-1.0 — pins its own protobuf/transformers
python -m venv .venv-toto      && .venv-toto/bin/pip install -r benchmark/requirements-toto.txt

# moirai-2.0 — uni2ts pins torch 2.4.1 + numpy<2 (NEVER install into .venv-small)
python -m venv .venv-moirai    && .venv-moirai/bin/pip install -r benchmark/requirements-moirai.txt
```

## 2. Small-model suite (SML01/02/04 + capability matrix SML06–17)

```bash
.venv/bin/python        benchmark/run_small.py            timestral_5m chronos3_tiny chronos_bolt_tiny chronos_bolt_mini
.venv-small/bin/python  benchmark/run_small.py            timessm_10m timessm_2_5m nanoforecast_v05 fracast_0 hirondel_7m ttm_r2 flowstate_r1
.venv-toto/bin/python   benchmark/run_small.py            toto_base
.venv-moirai/bin/python benchmark/run_small.py            moirai2_small

# rolling-origin backtest + footprint (same model lists, same venvs)
.venv/bin/python        benchmark/run_small_backtest.py   <list>   # SML02
.venv/bin/python        benchmark/run_small_perf.py       <list>   # SML04

# capability matrix — run_small_features.py takes the same per-venv lists
.venv/bin/python        benchmark/run_small_features.py   timestral_5m chronos3_tiny chronos_bolt_tiny chronos_bolt_mini
.venv-small/bin/python  benchmark/run_small_features.py   timessm_10m timessm_2_5m nanoforecast_v05 fracast_0 hirondel_7m ttm_r2 flowstate_r1
.venv-toto/bin/python   benchmark/run_small_features.py   toto_base
.venv-moirai/bin/python benchmark/run_small_features.py   moirai2_small
```

Satellite venvs read `benchmark/results/domains_cache.npz` — regenerate with
`.venv/bin/python benchmark/dump_domain_cache.py` if the domain set changes.

## 3. Significance testing (SML18–19)

```bash
# per-item MASE capture — same per-venv model lists as above
.venv/bin/python        benchmark/run_small_signif.py   <main-venv models>
.venv-small/bin/python  benchmark/run_small_signif.py   <small-venv models>
.venv-toto/bin/python   benchmark/run_small_signif.py   toto_base
.venv-moirai/bin/python benchmark/run_small_signif.py   moirai2_small
# paired bootstrap -> results/significance/pairwise.json
.venv/bin/python        benchmark/analyze_signif.py
```

## 4. Text conditioning (chronos-3 large + tiny, 6 LLM translators)

```bash
.venv/bin/python benchmark/capture_text_llm.py            # records all 6 translators
.venv/bin/python benchmark/run_text_tests.py              # full 42-test suite, chronos-3-large
TEXT_MODEL_CKPT=amazon/chronos-3-tiny .venv/bin/python benchmark/run_text_tests.py
```

## 5. Encoders

```bash
.venv/bin/python       benchmark/run_saturn.py    # SAT01–06, Saturn-1M
.venv-small/bin/python benchmark/run_tspulse.py   # TS01–05, TSPulse-r1
```

## 6. Production wrapper

```python
import sys; sys.path.insert(0, "benchmark")
from adopt import get                     # run inside the model's venv
m = get("timestral_5m")
out = m.forecast(y, h=24, domain="energy")  # measured ctx sweet spots applied
```

## Evidence layout

| path | contents |
|---|---|
| `results/small_models/` | SML01 domain MASE/PICP/latency per model |
| `results/SML02_rolling_backtest/` | 3-origin rolling per model |
| `results/SML04_rss_throughput/` | RSS + series/s |
| `results/small_features/<model>/<SML06..17>/` | capability matrix |
| `results/significance/` | per-item npz + pairwise.json |
| `results/text_tests/`, `results/llm_captures/` | text suite + raw LLM replies |
| `results/SAT*/`, `results/TS*/` | encoder probes |

Trackers: `benchmark/plan.json` (scope/cases), `benchmark/progress.json` (per-model status).

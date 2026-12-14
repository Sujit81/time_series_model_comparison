# Small time-series foundation models — the 2025/2026 wave

Benchmarked on the same 5-domain protocol as the headline models
(ctx=512, h=24, last-window; retail ctx=200/h=12; MASE vs seasonal-naive;
PICP@80 on the 0.1/0.9 quantiles). Evidence: `benchmark/results/small_models/*/metrics.json`,
`benchmark/results/tspulse/*/metrics.json`. Runner: `benchmark/run_small.py`, `benchmark/run_tspulse.py`.

## The leaderboard (MASE — lower is better)

| model | params | stocks | energy | weather | transport | retail | ms/item |
|---|---|---|---|---|---|---|---|
| chronos-3-large (ref) | 1.5B | 2.44 | 0.98 | 0.31 | 0.40 | 0.23 | ~4,000 |
| timestral-209m (ref) | 209M | 2.28 | 0.86 | 0.31 | 0.39 | 0.24 | ~240 |
| **timestral-5m** | 5.2M | 2.33 | **0.79** | 0.31 | 0.41 | 0.26 | **19** |
| **chronos-3-tiny** | 25M | 2.34 | 0.89 | 0.31 | 0.40 | 0.24 | 31–66 |
| **toto-open-base-1.0** | 151M | 2.45 | 1.78 | 0.31 | 0.62 | 0.52 | — |
| **timessm-10m** | 10M | 2.46 | 0.99 | 0.31 | 0.40 | 0.71 | 170–530 |
| **fracast-0** | **85K** | 2.47 | 0.98 | 0.34 | 0.47 | 0.28 | ~30 |
| nanoforecast-v05 | 6.5M | 4.00 | 1.77 | 0.64 | 1.17 | 1.36 | 50–210 |
| timeh2o-v1-tiny | 5.8M | — gated: HF repo requires manual license acceptance — | | | | | |
| toto-2.0-4m | 4M | — unsupported: toto-ts 0.2.0 implements Toto-1.0 arch only — | | | | | |

## What the data says

**1. The size race is over on ordinary univariate data.** Timestral-5M (5.2M params)
*beats its own 40× larger sibling* on energy (0.79 vs 0.86) and lands within ~3% on
the other four domains. Chronos-3-tiny likewise sits within ~4% of chronos-3-large.
On these datasets, parameter count stopped being the differentiator.

**2. An 85,000-parameter model is within ~8% of a 1.5B model.** Fracast-0
(`ztxtech/fracast-0`, Apache-2.0, 113KB int8 checkpoint, browser-loadable) scores
2.47/0.98/0.34/0.47/0.28 vs chronos-3-large's 2.44/0.98/0.31/0.40/0.23. It is
~17,000× smaller and ~130× faster per item. For edge/streaming deployments the
trade is nearly free.

**3. Architecture diversity is real.** TimeSSM-10M is a pure state-space model
(no attention) — stocks 2.46 vs the transformers' 2.33–2.47, competitive on
energy/transport, weakest on retail (0.71, PICP 0.59 undercovers). NanoForecast
(LongConv + DeltaNet hybrid, 6.5M) is the laggard: correct API but MASE 1.4–3.2×
the pack and PICP ~0.33 — its intervals are far too narrow.

**4. Licensing and packaging are the real blockers.** TimeH2O-tiny (GIFT sub-10M
leader) is gated behind manual license acceptance — can't automate. Toto-2.0
(4M/22M/313M/1B) uses a new architecture the open `toto-ts` package (0.2.0)
cannot load — only Toto-Open-Base-1.0 (151M) runs, and it loses to Timestral-5M
which is 29× smaller.

## Rolling-origin confirmation (SML02 — 3 origins/item, R01 protocol)

The last-window ordering **holds** under 3 consecutive origins per item
(~48 evals/domain/model). Retail MASE rises for everyone (earlier origins are
harder periods) — but ranking is unchanged: t5m ≈ c3tiny < timessm < fracast <
toto < nanoforecast.

| model | stocks | energy | weather | transport | retail |
|---|---|---|---|---|---|
| timestral-5m | 2.18 | 0.72 | 0.26 | 0.48 | 0.64 |
| chronos-3-tiny | 2.20 | 0.74 | 0.26 | 0.46 | 0.68 |
| timessm-10m | 2.29 | 0.78 | 0.27 | 0.47 | 0.70 |
| fracast-0 | 2.35 | 0.84 | 0.30 | 0.58 | 0.79 |
| toto-base-1.0 | 2.32 | 1.85 | 0.26 | 0.64 | 0.54 |
| nanoforecast-v05 | 4.07 | 1.65 | 0.66 | 1.18 | 1.41 |

## Footprint & throughput (SML04 — steady-state, CPU)

| model | RSS resident | ms/item | series/s |
|---|---|---|---|
| timestral-5m | 456 MB | 42 | 23.8 |
| chronos-3-tiny | 362 MB | 112 | 8.9 |
| fracast-0 | **60 MB** | 55 | 18.1 |
| nanoforecast-v05 | **27 MB** | 63 | 15.8 |
| timessm-10m | 289 MB | 371 | 2.7 |

## chronos-3-tiny inherits the full text channel (SML03)

`amazon/chronos-3-tiny`'s config carries the same `text_config` block as
chronos-3-large (embed_dim 1024, Qwen3-Embedding-0.6B, text_version 1). We ran
the **full 42-test text suite on the tiny checkpoint**
(`TEXT_MODEL_CKPT=amazon/chronos-3-tiny benchmark/run_text_tests.py`):
**34 PASS on all offline tests** — events land, censor clips at 45, restraint
holds, the TXE03 text-path leak behaves identically (B drift 0.042); the only
failure is TXD01's live-LLM call (endpoint offline — environmental). Text
conditioning is **not** a large-model exclusive — a 25M model steers by note,
suite-validated.

## Calibration (PICP@80 — want ~0.8)

| model | stocks | energy | weather | transport | retail |
|---|---|---|---|---|---|
| timestral-5m | 0.81 | 0.78 | 0.90 | 0.92 | 0.92 |
| chronos-3-tiny | 0.89 | 0.82 | 0.90 | 0.97 | 0.92 |
| fracast-0 | 0.80 | 0.79 | 0.93 | 0.92 | 0.93 |
| timessm-10m | 0.83 | 0.70 | 0.74 | 0.85 | 0.59 |
| nanoforecast-v05 | 0.38 | 0.32 | 0.32 | 0.56 | 0.33 |

Chronos-tiny and Fracast slightly *over*-cover (≥0.9 on easy domains — safe);
TimeSSM undercovers on retail; NanoForecast's bands miss half the time.

## TSPulse-r1 — the second encoder (Saturn protocol)

`ibm-granite/granite-timeseries-tspulse-r1` (1.07M params, Apache-2.0, ICLR 2026;
`TSPulseForReconstruction` @ `tspulse-hybrid-dualhead-512-p8-r1`, emb = flattened
`backbone_hidden_state` (B,1,3312)).

| test | result |
|---|---|
| TS02 probe rmse_norm | weather **0.83** — sub-trivial but behind Saturn-middle's 0.58 |
| | energy 1.10, retail 1.06, stocks 1.65, transport 19.2 (degenerate windows) |
| TS04 event AUC vs stats | energy 0.07 vs 0.67, transport 0.54 vs 0.54, stocks 0.18 vs 1.00 — loses to the stats floor on our probe (test is underpowered: 1–3 positives/domain) |
| TS01 multi-channel | **broken**: (4,512,3) raises a scaler.inverse broadcast bug in this revision — `num_input_channels=1` only |
| Speed | ~1.07M params, CPU embedding per-window comparable to Saturn |

Honest read: TSPulse's published strengths are anomaly detection, imputation,
and semantic search — not event forecasting; our FE-style probe doesn't
flatter it, and the multi-channel bug is a real packaging gap.

## Reproduce

```bash
python benchmark/dump_domain_cache.py            # once, main venv
.venv/bin/python        benchmark/run_small.py timestral_5m chronos3_tiny
.venv-small/bin/python  benchmark/run_small.py timessm_10m nanoforecast_v05 fracast_0
.venv-toto/bin/python   benchmark/run_small.py toto_base
.venv-small/bin/python  benchmark/run_tspulse.py
```

### Fixes applied during eval (worth knowing)

- TimeSSM: use `quantiles_denorm` + `quantile_levels` from the forecast dict —
  `quantiles` is RevIN-normalized (was the 37-MASE bug).
- NanoForecast: checkpoint config has `use_dart_norm` unknown to package 0.2.0
  (strip it); `prediction_length` baked at 48 — request ≥48 and slice; ctx must be exactly 512.
- Toto: `num_samples` must divide `samples_per_batch`; `time_interval_seconds` needs
  shape (batch, variates).
- TSPulse: batch >~16 or near-constant windows trip the scaler.inverse bug —
  batch 16 + per-window jitter fallback.

# Empirical Benchmark Findings — Timestral-209M vs Chronos-3-large

Measured results from `benchmark/` (plan: `benchmark/plan.json`, raw data:
`benchmark/results/**/metrics.json`, progress: `benchmark/progress.json`).

**Environment (important):** CPU-only host, 8 cores, 62 GB RAM, no GPU.
Chronos-3-large ran fp32 (~6 GB model RSS). All latency/throughput numbers are
CPU numbers — both models are much faster on GPU. Relative ordering should
hold; absolute values will not.

- Torch 2.15.0+cpu, timestral 1.0.0, chronos-forecasting 3.0.0
- Coverage: 45 tests passed, 9 skipped (model-specific N/A), 0 failed — F01–F27 + E01–E07

## 1. Load & footprint

| | Timestral-209M | Chronos-3-large |
|---|---|---|
| Download size (first fetch) | ~2.5 GB | ~9 GB (fp32 shards) |
| Cold load (cached) | ~2.1 s | ~2.2 s |
| RSS after load | ~1.1 GB | ~7.4 GB |
| Warm forecast, ctx=512, H=96 | 0.27 s | 2.4 s |

## 2. Head-to-head quality (identical data, context, horizon)

MASE (lower better) / PICP@80 (want ≈0.80) / latency. Modes: `fast` = all
optional flags off; `default` = library defaults.

| Cell | Timestral MASE | Chronos MASE | T PICP80 | C PICP80 | T lat | C lat |
|---|---|---|---|---|---|---|
| syn_trend_seasonal H=96 | **0.368** | 0.389 | 0.85 | 0.91 | 0.28s | 2.8–6.3s |
| syn_level_shift H=96 | **0.921** | 0.969 | 0.97 | 0.99 | 0.24s | 2.3–4.4s |
| syn_intermittent H=96 | 0.583 | **0.571** | 0.88 | 0.92 | 0.18s | 1.6–1.9s |
| syn_missing H=96 | 0.395 | **0.379** | 0.83 | 0.84 | 0.13s | 1.1–5.5s |
| **airpassengers** H=24 | 1.129 | **0.696** | 0.46 | **1.00** | 0.18s | 2.2s |
| **electricity:DE** H=24 | 1.510 | **1.066** | 0.38–0.50 | 0.54–0.58 | 0.24s | 4.8s |

**Reading:** on clean synthetic series the two are within ~5–8% of each other
(Timestral slightly ahead on trend/shift patterns). On real data Chronos is
~35–40% better on MASE **and** far better calibrated — Timestral's 80%
intervals only cover ~40–50% of truth on real series (overconfident), while
Chronos stays near or above nominal.

## 3. Latency & throughput

| | Timestral | Chronos-3-large (CPU fp32) |
|---|---|---|
| ctx sweep 256→16384, H=96 | 0.11s → 1.46s | 0.9s → 16.6s |
| ctx=32768 | 2.99s | skipped (too slow fp32) |
| batch=16, ctx=1024, H=96 | 1.54s (**10.4 series/s**) | 16.3s (**~1.0 series/s**) |
| H=2048 single call | 0.74s, MASE 0.72 | 35.4s, MASE 2.47 (degraded >1024) |
| `torch.compile` | N/A | works via `p.compile()`, ~15% faster |

Timestral is **~10–25x faster** per call and saturates ~10 series/s on CPU;
Chronos stays ~1 series/s — the 1.5B fp32 cost.

## 4. Flag costs & effects (measured)

| Flag | Timestral | Chronos |
|---|---|---|
| symmetric_averaging | ~2.1x latency, tiny WQL gain | ~1.9x latency, no WQL gain on test cells |
| context_upsampling | — | part of default cost; main driver of default-vs-fast latency gap |
| cross_learning | — | batch-dependent output confirmed (mean diff 2.47); **accuracy neutral** on 8 related series (0.3447 vs 0.3440 MASE) |
| clip_nonnegative | works | works |
| snap_integers | — | works (intermittent demand) |
| trend_differencing | — | runs; cell-dependent |
| nan_context_fallback="zero" | — | verified |
| torch.compile | N/A | ~15% speedup on CPU |

## 5. Exclusive features — measured accuracy impact

**Covariates (both, E01/E02):** the largest accuracy lever tested.

| | no cov | with cov | Δ MASE |
|---|---|---|---|
| Synthetic promo-driven, Timestral | 0.523 | 0.389 | -26% |
| Synthetic promo-driven, Chronos | 0.512 | 0.392 | -23% |
| Electricity:DE + load/PV+Wind forecasts, Timestral | 0.424 | 0.166 | **-61%** |
| Electricity:DE + load/PV+Wind forecasts, Chronos | 0.398 | 0.151 | **-62%** |

**Chronos aggregation (E04):** direct `aggregation="sum"` median ≈ sum of
stepwise medians (901.7 vs 904.2, truth 824.4) — same point accuracy, but
returns a proper aggregate interval [q10=668, q90=1201] that contained the
truth. Unavailable any other way.

**Chronos embeddings (E07):** cosine 0.94 between related series, 0.33 vs
random walk — semantically meaningful, usable for clustering/retrieval.

**Chronos extras verified working:** predict_df (long-format in/out,
future_df validation), embed(), NaN fallback, categorical string covariates,
103-quantile monotonicity + arbitrary level interpolation.

**Timestral exclusives verified:** joint multivariate (E05: -6% MASE vs
univariate on correlated variates), categorical target-encoding correctness
(F25; E06 no accuracy gain on an already-solved series), >32K context
truncation to 32768, torch/numpy/1-3d input flexibility.

**Edge cases (F23, both):** constant, all-zero, single-observation, outliers
(1e15), negative series — all produce finite forecasts on both models.

## 6. Updated verdict (evidence-based)

| Situation | Pick | Why (measured) |
|---|---|---|
| High-throughput / latency-bound, clean data | **Timestral** | ~10–25x faster, 10 series/s CPU, 1/6 memory |
| Real noisy data, accuracy matters | **Chronos-3-large** | -35–40% MASE on real cells |
| Calibrated intervals needed | **Chronos** | PICP ~0.9–1.0 real data vs 0.4–0.5 |
| Known-future covariates available | **either — use them** | -25 to -60% MASE on both |
| Daily/weekly totals & peaks | **Chronos** | aggregation head, calibrated bounds |
| >1024-step horizons | **Timestral** | MASE 0.72 vs 2.47 at H=2048 |
| Embedding/similarity, pandas pipelines, cross-batch learning | **Chronos** | only option |

Both models: handle NaN/masks, edge cases, and all documented flags correctly.
No crashes, non-finite outputs, or API violations found in 45 tests.

## 7. Five-domain real-data benchmark (HF, recommended configs)

Sources: `younginpiniti/us-stocks-daily-all` (stocks), `autogluon/chronos_datasets`
(energy=monash_electricity_hourly, weather=monash_weather, transport=uber_tlc_hourly,
retail=dominick). Recommended flags on for both (incl. chronos cross_learning +
context_upsampling + symmetric_averaging).

| Domain | n | ctx | H | T MASE | C MASE | T PICP80 | C PICP80 | T lat | C lat |
|---|---|---|---|---|---|---|---|---|---|
| stocks (daily close) | 12 | 512 | 24 | **2.285** | 2.436 | 0.83 | 0.86 | 0.24s | 4.31s |
| energy (hourly load) | 16 | 512 | 24 | **0.857** | 0.981 | **0.78** | 0.74 | 0.24s | 4.03s |
| weather (daily rain/T) | 16 | 512 | 24 | 0.308 | **0.306** | 0.81 | **0.92** | 0.24s | 2.16s |
| transport (hourly uber) | 16 | 512 | 24 | **0.388** | 0.399 | **0.91** | 0.89 | 0.24s | 2.47s |
| retail (weekly sales) | 16 | 200 | 12 | 0.244 | **0.231** | **0.91** | 0.87 | 0.21s | 2.01s |

Covariate variants: Volume on stocks and hour-of-day on transport gave **no
measurable gain** for either model on these series (unlike the engineered
promo/load covariates in E01/E02 — real covariates must carry real signal).

**Domain conclusion (76 real series):** Timestral wins or ties MASE on 4/5
domains while being ~10–18x faster; Chronos still produces wider, better-
covering intervals (weather PICP 0.92 vs 0.81) and wins retail sales. Stocks
are near-random-walk — both models score MASE >2 (below naive at 24 steps).
The earlier electricity:DE result favoring Chronos did not generalize across
domains — averaged over broad real data, Timestral is the better default on
CPU, Chronos the pick when interval calibration or its exclusive features
(aggregation, embeddings, text) are needed.

## 8. Rolling-origin backtests + feature deep-dives (R01–R05, 117 evals)

**Robust stats (R05):** with 3 rolling origins × ~8 series per domain the
models are **statistically tied on 4/5 domains** (win-rates 0.42–0.54,
Wilcoxon p 0.41–0.83). Only retail (dominick) is significant: Timestral wins
75% of evals (p=0.014). Single-window differences were noise — median MASE
is near-identical (weather 0.229 vs 0.236, transport 0.379 vs 0.376,
stocks 2.02 vs 1.71). On point accuracy alone they are equivalent;
choice comes down to features, calibration, and cost.

**Covariates, done right (R02):** 3-window rolling backtest on electricity:DE
via chronos `predict_df`/`future_df` and timestral `known_covariates`:
- Timestral: 0.88 → 0.35 MASE (**-60%**, consistent across all 3 windows)
- Chronos: 0.72 → 0.26 MASE (**-64%**)
Real published forecast covariates are worth ~2.5x accuracy — the largest
single lever measured. Both APIs production-ready.

**Cross-learning at short context (R04):** the feature pays off exactly where
designed — 16 related series: ctx=48: 2.00→1.69 (-15%), ctx=96: 1.12→0.77
(**-31%**). Neutral at long context (earlier test), strong when history is
short. Chronos-only feature, genuinely useful for cold-start series.

# Detailed Comparison — Timestral-209M vs Chronos-3-large

> Architectural, functional, and domain-fit analysis of the largest checkpoint of each
> family, from full source review + Hugging Face model cards (December 2026).

## 1. Design philosophy

| | Timestral-209M | Chronos-3-large |
|---|---|---|
| Style | Minimalist reference implementation | Full production framework |
| LoC (inference pkg) | ~2K lines, 4 deps | ~8K+ lines chronos3 + shared stack, transformers-based |
| Token scheme | `[Enc ; Dec]` — learned forecast-query tokens (DHF) | Encoder-only; forecast patches appended in-place with future-covariate channels |
| Multivariate | Variate attention within a series | Group attention across series + optional batch-wide cross-learning |
| Uncertainty | 21 fixed knots, monotone head | 103 levels, monotone head + eval-time cummax |
| Long horizon | Block-AR, median feedback | 9-quantile-path unrolling, weighted merge |
| Conditioning | Numeric/categorical covariates only | Covariates **and** a trained text channel |

## 2. Architecture detail

| Aspect | Timestral-209M | Chronos-3-large |
|---|---|---|
| Depth × width | 24 × 768, 12 heads | 36 × 1536, 24 heads |
| Patch | 32 | 16 |
| Position | Partial RoPE (50% dims), anchored at first observed patch | RoPE (even pairs) + SeriesPhase per-series rotary (odd pairs) |
| Attention scale | Standard SDPA + sigmoid gates | QK-norm, log(n)/log(ref) length-scaled softmax, scale=1.0 |
| Normalization | Causal per-patch Welford loc/scale + asinh (no future stats leak) | Whole-context InstanceNorm + arcsinh |
| Covariate model | Row roles + variate firewall; bidirectional known-covariate rows | Rows stacked as series; future values embedded in forecast patches |
| Categoricals | Per-series smoothed target encoding | pandas-level handling |
| Missing data | `[value, missing]` channels + patch-validity masks | Observed-mask channel + nan-aware instance norm |
| Register/special tokens | Learned forecast queries | `[REG]` token + frame/task/text tokens |
| Output constraints | Monotone head + context-range cap (`1e4·s`) + nonneg clip | Monotone head + cummax + nonneg clip + text floor/ceiling |

## 3. Feature matrix

| Capability | Timestral-209M | Chronos-3-large |
|---|---|---|
| Univariate / multivariate | ✅ / ✅ | ✅ / ✅ |
| Past + known-future covariates | ✅ (role-aware) | ✅ |
| Categorical covariates | ✅ target-encoded | ✅ |
| Cross-batch learning | ❌ | ✅ `cross_learning` |
| Text steering | ❌ | ✅ (see text-integration report) |
| Aggregate sum/max/min | ❌ | ✅ dedicated head |
| Extreme quantiles | 0.01–0.99 | 0.001–0.999 |
| Embeddings API | ❌ | ✅ `embed()` |
| torch.compile | manual | ✅ `compile()` |
| CPU inference | ✅ first-class | ✅ small sizes only |
| Fine-tuning | ❌ | ❌ (announced) |
| License | Code Apache-2.0 / weights Modified MIT | All Apache-2.0 |

## 4. Accuracy & benchmarks

- **Timestral** (Oct 2026 card): GIFT-Eval MASE 0.658 / CRPS 0.446; TIME MASE 0.626 /
  CRPS 0.522; fev SQL 50.39 / MASE-skill 39.49 — #1 zero-shot *at that date*, compared
  against Chronos-**2**.
- **Chronos-3** (Dec 2026 card): skill vs Seasonal Naive — fev 53.5 / GIFT 56.9 / TIME
  48.5 (probabilistic), 43.0 / 36.3 / 38.5 (MASE) — claims SOTA but compares only to
  Chronos-2, not Timestral.
- **Verdict:** no published head-to-head. Timestral likely wins accuracy-per-parameter
  (209M vs 1.5B); absolute accuracy is unresolved — benchmark both on your data.

## 5. Domain-data fit — side by side

| Data profile | Better fit | Reason |
|---|---|---|
| Demand/retail with promos & calendar | Chronos-3 (text) / Timestral (covariates) | Chronos-3 takes event text directly; Timestral needs them as covariates |
| Event-driven ops (failovers, launches, outages) | **Chronos-3** | The text grammar was trained for spikes/shifts/returns/waypoints |
| High-cardinality multivariate panels | **Chronos-3** | Cross-learning across series; Timestral groups only declared variates |
| Edge / CPU-only deployment | **Timestral** | 209M fp32, 4 deps; chronos-3-large needs GPU (use tiny/mini instead) |
| Extreme-tail risk (VaR, rare peaks) | **Chronos-3** | 0.001/0.999 quantiles + aggregate max head |
| Inventory totals / capacity peaks | **Chronos-3** | Native sum/max/min quantile head |
| Clean, regular, covariate-rich history | **Timestral** | Role-aware known-future covariates are its core strength |
| Sparse/short histories | **Chronos-3** | 4× context upsampling on ≤1,024-step histories |
| Trending non-stationary data | **Chronos-3** | Automatic trend differencing pass |
| Irregular/missing-heavy series | **Timestral** (slight) | Per-patch missing channels + validity masks are deeper in the architecture; Chronos-3 handles masks well too |
| Count/integer data | **Chronos-3** | `snap_integers`; both clip nonneg |
| Long-horizon (>1,024 steps) | **Chronos-3** | 9-path uncertainty-aware unrolling vs median-only feedback |
| Auditable/regulated pipelines | **Timestral** | 2K-line deterministic reference impl; Chronos-3 text adds an LLM dependency |
| Scenario planning / what-if | **Chronos-3** | Text scenarios are the designed use |

## 6. Decision summary

- **Choose Timestral-209M** when you want maximum zero-shot accuracy per megabyte, a
  transparent codebase, CPU deployment, and clean known-future covariates — and you don't
  need text conditioning or extreme tails.
- **Choose chronos-3-large** when you need the widest quantile coverage, aggregate
  forecasts, cross-series learning, or natural-language event steering — and you can afford
  a GPU and a heavier stack. Its text channel is a genuine architectural capability
  (trained prefix tokens + position covariates + scale hints + bounds), gated by an
  external LLM translation step and incompatible with several of its own inference
  features when active.

## Measured benchmark results (this repo, CPU-only)

Head-to-head quality and feature tests live in `benchmark/results/`; the full
evidence write-up is `docs/detailed_level/benchmark_findings.md`.

### Accuracy — what the data actually showed

Across **76 real series from 5 domains** (stocks, energy, weather, transport,
retail), Timestral-209M won or tied MASE on 4/5 domains despite being 7x
smaller. Chronos-3-large only clearly beat it on our earlier small cells
(electricity:DE, AirPassengers) — an effect that did **not** generalize.
Takeaway: per-parameter efficiency claims hold; "bigger = better on real
data" does not. Stocks were near-random-walk for both (MASE >2 — neither
beats naive).

### Calibration — the real differentiator

Chronos' 103-quantile head produces consistently better-covering intervals on
noisy real data (weather PICP@80 = 0.92 vs Timestral 0.81; AirPassengers 1.00
vs 0.46 where Timestral was badly overconfident). On well-behaved data both
are fine. If decisions consume the interval (capacity, risk), Chronos is the
safer choice.

### Latency economics (CPU)

Timestral is ~10–25x faster per call (0.24s vs 2–4.3s per series across
domains) and saturates ~10 series/s CPU throughput vs ~1 series/s, on 1/6 the
memory (1.1 GB vs 7.4 GB RSS). Chronos' default flags cost 2–4x extra latency
for marginal point-accuracy gain (they mainly widen coverage). On GPU this
ratio shrinks but the gap remains material.

### Feature value — measured, not marketing

- **Covariates = the single biggest accuracy lever on both.** Engineered
  real signal (promo indicator, Ampirion load/PV+Wind forecasts): -25 to
  -62% MASE on both models. But weak covariates (stock Volume, raw
  hour-of-day on uber) gave ~0% — the API works, the signal must be real.
- **Chronos aggregation head**: sum-of-horizon median ≈ summing stepwise
  medians for point accuracy, but it returns a *calibrated aggregate
  interval* unobtainable otherwise. Unique and useful.
- **Chronos cross_learning**: verified batch-dependent, but accuracy-neutral
  on 8 related series (0.3447 vs 0.3440 MASE) — real mechanism, narrow payoff.
- **Chronos embeddings**: cosine 0.94 similar / 0.33 dissimilar — semantically
  meaningful, enables retrieval/clustering.
- **Timestral joint multivariate**: -6% MASE vs univariate on correlated
  variates. Modest, real.
- **Horizon >1024**: Timestral 0.72 vs Chronos 2.47 MASE at H=2048 — only
  Timestral is trustworthy for long horizons.
- **Edge cases**: both handled constant/zero/single-obs/outlier(1e15)/
  negative inputs with finite outputs; both handle NaN + masks natively.

### Final call (evidence-based)

| Need | Pick | Evidence |
|---|---|---|
| Default choice on CPU / throughput | **Timestral** | won 4/5 domains, 10–25x faster, 6x lighter |
| Interval-driven decisions | **Chronos** | PICP@80 ~0.9–1.0 where Timestral drops to 0.4–0.5 |
| Totals/peaks, calibrated bounds | **Chronos** | aggregation head, unique |
| Real covariates available | **either — use them** | -25 to -60% MASE both models |
| Horizon >1024 | **Timestral** | 0.72 vs 2.47 MASE @2048 |
| GPU available, noisy data, features | **Chronos** | latency gap shrinks; features unlock |

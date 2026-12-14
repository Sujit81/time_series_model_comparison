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
evidence write-up is `docs/detailed_level/benchmark_findings.md`. Headline:

- Timestral ~10–25x faster per call, ~10 series/s CPU throughput, 1/6 memory.
- Chronos-3-large ~35–40% lower MASE on real data and far better calibrated
  (PICP@80 ~0.9–1.0 vs 0.4–0.5); near-parity on clean synthetic data.
- Covariates are the biggest accuracy lever on both (-25 to -60% MASE).
- Chronos aggregation head gives calibrated aggregate intervals; embeddings
  are semantically meaningful; cross-learning was accuracy-neutral in our test.
- Timestral wins clearly past 1024-step horizons (0.72 vs 2.47 MASE at 2048).

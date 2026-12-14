# Timestral-209M vs Chronos-3-large — High-Level Comparison

> Largest available model of each family, as of December 2026.
> Both are encoder-style patch transformers with 32K context and non-crossing quantile heads.

## Side-by-side

| Dimension | Timestral-209M (Mistral AI) | Chronos-3-large (Amazon) |
|---|---|---|
| Released | Oct 2026 | Dec 6, 2026 |
| Parameters | 209M | 1.5B (~7x larger) |
| Weight size | 837 MB (fp32) | 3.02 GB (fp16) |
| Architecture | 24L, d=768, time+variate attention, DHF decode tokens | 36L, d=1536, time+group attention, encoder-only |
| Patch size | 32 steps | 16 steps |
| Context | 32,768 steps | 32,768 steps |
| Single-pass horizon | 1,024 steps | 1,024 steps |
| Longer horizon | Block-AR with median feedback | Multi-quantile-path unrolling (9 paths) |
| Quantiles | 21 (0.01–0.99) | 103 (0.001–0.999) |
| Multivariate | Variate attention within a series | Group attention across series + cross-learning over the batch |
| Covariates | Past, known-future, categorical (target-encoded) | Past, known-future, categorical (pandas API) |
| Text steering | ❌ | ✅ (LLM translate → Qwen3 embed → prefix tokens) |
| Aggregate forecasts | ❌ | ✅ sum / max / min head |
| GPU required | No (CPU-friendly) | Yes (base/large); smaller sizes run on CPU |
| Dependencies | 4 packages | torch + transformers + accelerate + einops + pandas |
| License (weights) | Modified MIT | Apache-2.0 |
| Fine-tuning | ❌ | ❌ (announced) |
| Benchmarks | #1 zero-shot on GIFT-Eval / TIME / fev-bench **at Oct 2026 launch** | Claims SOTA on same three benchmarks (Dec 2026) |

## Benchmark claims

Both claim SOTA on GIFT-Eval, TIME, and fev-bench. Timestral's card (Oct 2026) compares
against Chronos-**2**, not Chronos-3 (released later). Metrics are not directly comparable
(Timestral reports raw MASE/CRPS; Amazon reports skill % vs Seasonal Naive). **No
head-to-head numbers are published — treat both claims as unverified relative to each other
until evaluated on your own data.**

## Quick verdict

| If you need… | Pick |
|---|---|
| CPU-only / edge / minimal deps | Timestral (or chronos-3-tiny/mini) |
| Best accuracy per parameter | Timestral-209M |
| Text/event conditioning | Chronos-3 (only option of the two) |
| Extreme tail quantiles (0.001/0.999) | Chronos-3 |
| Sum / peak-over-horizon forecasts | Chronos-3 |
| Fully permissive weights license | Chronos-3 (Apache-2.0) |
| Small, auditable codebase | Timestral (~2K lines, no framework lock-in) |
| pandas-native workflow, batch pipelines | Chronos-3 |
| Cross-series learning within a batch | Chronos-3 |

## Measured results (CPU-only, `benchmark/`)

| | Timestral-209M | Chronos-3-large |
|---|---|---|
| Forecast latency / series (5 domains) | **~0.24 s** | 2.0–4.3 s |
| Throughput (batch 16) | **~10 series/s** | ~1 series/s |
| MASE across 76 real series (5 domains) | **won/tied 4/5 domains** | won retail only |
| Interval calibration PICP@80, noisy data | 0.4–0.8 | **0.9–1.0** |
| With known-future covariates | -25 to -61% MASE | -23 to -62% MASE |
| Horizon >1024 steps | MASE 0.72 @2048 | degraded (2.47) |

On broad real data **Timestral is the better CPU default** (comparable or
better accuracy at ~10–25x speed); **Chronos** pays off for calibrated
intervals, aggregates, embeddings, and text conditioning.

Full evidence: `docs/detailed_level/benchmark_findings.md`.

Detailed analysis: `docs/detailed_level/timestral.md`, `docs/detailed_level/chronos3.md`,
`docs/detailed_level/chronos3_text_integration.md`.

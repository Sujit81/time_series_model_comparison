# Timestral — High-Level Report

> Mistral AI's time series foundation model family for zero-shot probabilistic forecasting.
> Released: October 2026 | Largest model: **Timestral-209M** | Code: [mistralai/timestral](https://github.com/mistralai/timestral) | Weights: [mistralai/Timestral-209M](https://huggingface.co/mistralai/Timestral-209M)

## What it is

A family of four patch-transformer forecasting models (5M / 28M / 123M / 209M parameters) that
forecast univariate and multivariate series with covariates, outputting 21 quantiles per step.
Ranked #1 among pretrained/zero-shot models on GIFT-Eval, TIME, and fev-bench at launch.

## Key features

| Feature | Detail |
|---|---|
| Parameters | 209M (largest of 4 sizes, all Pareto-optimal) |
| Architecture | 24-layer causal patch transformer; time attention + variate attention |
| Context | Up to 32,768 steps (1,024 patches of 32 steps) |
| Horizon | 1,024 steps per forward pass; longer via block-autoregressive decode |
| Output | 21 non-crossing quantiles (0.01–0.99) per step |
| Multivariate | Joint forecasting of a series' variates via variate attention |
| Covariates | Past-only, known-future (native, causal), categorical (target-encoded) |
| Missing data | First-class: NaN + observation masks built into patch embeddings |
| Decoding | DHF (Decoupled Horizon Forecasting) — separate learned forecast-query tokens |
| Inference | PyTorch, CPU or GPU; ~837 MB fp32 weights |
| Dependencies | torch, numpy, safetensors, huggingface_hub only |
| License | Code Apache-2.0; weights Modified MIT |
| Fine-tuning | Not supported (inference-only repo) |

## Benchmarks (209M, zero-shot)

| Benchmark | Metric | Score | Rank |
|---|---|---|---|
| GIFT-Eval | MASE / CRPS | 0.658 / 0.446 | #1 zero-shot |
| TIME (98 tasks) | MASE / CRPS | 0.626 / 0.522 | #1 |
| fev-bench (100 tasks) | SQL / MASE skill | 50.39 / 39.49 | #1 |

## Pros

- **Best-in-class accuracy per parameter** — SOTA zero-shot at launch with only 209M params
- **CPU-friendly** — runs without GPU; tiny dependency footprint (4 packages)
- **Elegant covariate handling** — known-future covariates natively supported inside a causal
  architecture; categorical covariates via built-in target encoding
- **Clean, auditable codebase** — ~2,000 lines, no framework lock-in, safetensors weights
- **Non-crossing quantiles by construction** — monotone head, no post-hoc sorting
- **Principled missing-data handling** — missing indicators embedded per patch
- **Permissive-ish license** — Modified MIT weights

## Cons

- **No text/NLP conditioning** — cannot consume natural-language event descriptions
- **No fine-tuning support** — zero-shot only; no training code released
- **Smaller quantile set** — 21 levels vs Chronos-3's 103; tails stop at 0.01/0.99
- **No aggregate forecasting** — no direct sum/max/min-over-horizon head
- **Young ecosystem** — repo accepts no PRs; smaller community than Chronos
- **Weights license is "Modified MIT"** — not standard Apache-2.0; check terms for commercial use

## Best-fit domains (summary)

Strong general-purpose forecaster: retail/demand, energy, finance, web traffic, IoT/sensors —
anywhere zero-shot quantile forecasting with covariates is needed and CPU inference matters.
See `docs/detailed_level/timestral.md` for the full domain analysis.

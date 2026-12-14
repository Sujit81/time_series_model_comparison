# Chronos-3 — High-Level Report

> Amazon's latest time series foundation model family — the first Chronos that can be
> **steered with natural language**.
> Released: December 6, 2026 | Largest model: **chronos-3-large (1.5B)** | Code: [amazon-science/chronos-forecasting](https://github.com/amazon-science/chronos-forecasting) | Weights: [amazon/chronos-3-large](https://huggingface.co/amazon/chronos-3-large)

## What it is

A family of five encoder-only transformer models (25M / 46M / 156M / 473M / 1.5B parameters)
for zero-shot univariate, multivariate and covariate-informed probabilistic forecasting —
with an optional text-conditioning channel that lets plain-language descriptions of upcoming
events steer the forecast. Claims SOTA zero-shot accuracy on fev-bench, GIFT-Eval and TIME.

## Key features

| Feature | Detail |
|---|---|
| Parameters | 1.5B (largest of 5 sizes) — ~3 GB fp16 weights |
| Architecture | 36-layer encoder-only transformer; time attention + cross-series group attention per layer |
| Context | Up to 32,768 steps (2,048 patches of 16 steps) |
| Horizon | 1,024 steps per forward pass; longer via multi-quantile-path unrolling |
| Output | 103 non-crossing quantiles (0.001–0.999) per step |
| Multivariate | Joint forecasting via group attention across related series |
| Covariates | Past-only + known-future; categorical supported via pandas API |
| Cross-learning | Default: series in a batch share information through group attention |
| Text steering | Natural-language event descriptions → structured statements → embedded prefix tokens |
| Aggregation head | Direct quantile forecasts of sum / max / min over the horizon |
| Inference tricks | Symmetric averaging, trend differencing, context upsampling, integer snapping |
| License | Apache-2.0 — code **and** weights (fully open) |
| Fine-tuning | Not yet (announced "coming soon") |

## Benchmarks (chronos-3-large, skill vs Seasonal Naive, %)

| Benchmark | Probabilistic (WQL/SQL) | Point (MASE) |
|---|---|---|
| fev-bench | **53.5** | **43.0** |
| GIFT-Eval | **56.9** | **36.3** |
| TIME | **48.5** | **38.5** |

## Pros

- **Text steering — unique capability** — inject known events ("promotion next week",
  "traffic returns Jan 31") directly into the forecast; deeply integrated, not a wrapper
- **Fully open** — Apache-2.0 weights *and* code, including the full text machinery
- **Widest quantile coverage** — 103 levels out to 0.001/0.999 tails
- **Native aggregate forecasts** — sum/max/min over horizon subsets, useful for capacity/inventory
- **Rich inference toolkit** — tuned defaults (upsampling, trend differencing, negation
  averaging) measurably improve accuracy
- **Cross-learning** — related series inform each other through group attention
- **Mature package** — pandas API, fev integration, HF `PreTrainedModel`, `torch.compile` support

## Cons

- **Heavy** — large needs a GPU; heaviest deps (transformers, accelerate, einops, pandas)
- **Text pipeline needs an external LLM** — translation runs on Amazon Bedrock (Claude by
  default); adds cost, latency, AWS dependency, and failure modes
- **Text disables key features** — no cross-learning, aggregation, symmetric averaging,
  upsampling, or horizons beyond 1,024 steps when text is used
- **Text is a trained sentence grammar, not free-form NLU** — the model only reads 11 fixed
  statement types; arbitrary prose must be translated first
- **Encoder cost at 32K context** — 2,048-token sequences per series; cross-learning multiplies
  attention cost across the batch
- **No fine-tuning yet** — zero-shot only at release

## Best-fit domains (summary)

Event-driven forecasting where domain knowledge exists as text: retail promotions, demand
shocks, infrastructure/failover, holidays/regional calendars, pricing — plus any workload
needing tail quantiles (0.1%–99.9%) or aggregate (sum/peak) forecasts. CPU/edge deployments
use tiny–small sizes instead. See `docs/detailed_level/chronos3.md` for the full analysis.

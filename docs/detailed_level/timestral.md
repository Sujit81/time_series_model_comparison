# Timestral — Detailed Technical Report

> Source studied: full clone of [mistralai/timestral](https://github.com/mistralai/timestral)
> (`/tmp/timestral`, ~2,000 lines of Python), HF model cards, the arXiv report (2610.37585).
> Focus: **Timestral-209M**, the largest checkpoint.

## 1. Overview

Timestral is Mistral AI's family of four time series foundation models (5M / 28M / 123M /
209M), built for zero-shot probabilistic forecasting of univariate and multivariate series
with a native covariate framework. The GitHub repo is **inference-only**: no training code,
no PRs accepted. The design goal is clearly stated in the report — solve the
horizon/context coupling problem (via *Decoupled Horizon Forecasting*) and the covariate
problem (via a *role-aware covariate framework*), on top of a synthetic-first training
pipeline.

### Model family

| Checkpoint | Params | Weights (fp32) | GIFT MASE / CRPS | TIME MASE / CRPS | fev SQL / MASE skill |
|---|---|---|---|---|---|
| Timestral-5M | 5M | 21 MB | 0.705 / 0.479 | 0.652 / 0.545 | 46.19 / 34.54 |
| Timestral-28M | 28M | 111 MB | 0.678 / 0.461 | 0.638 / 0.534 | 48.42 / 37.27 |
| Timestral-123M | 123M | 490 MB | 0.659 / 0.448 | 0.628 / 0.525 | 50.18 / 39.19 |
| **Timestral-209M** | **209M** | **837 MB** | **0.658 / 0.446** | **0.626 / 0.522** | **50.39 / 39.49** |

All four sit on the accuracy-vs-size Pareto front; diminishing returns between 123M and
209M are visible.

## 2. Architecture (from `config.json` + source)

| Component | Timestral-209M |
|---|---|
| Layers | 24, per `block_schedule`: mostly `time` blocks; `time_variate` every 4th (6 mixed blocks) |
| d_model / heads / MLP | 768 / 12 / SwiGLU hidden 2048 |
| Patch size | 32 steps; patch embed = `[values ‖ missing-mask]` → ResidualBlock(64 → 3072 → 768) |
| Positions | Partial RoPE (50% of head dims rotated), integer patch positions anchored at first observed patch |
| Attention | SDPA; optional `sdpa_sigmoid` output gate on both axes; two-stream mask splits context/horizon queries |
| Norms | RMSNorm (eps 1e-6), pre-norm residuals |
| Quantile head | ResidualBlock → `patch_size × 21` outputs; monotone non-crossing via cumsum of softplus increments around a free median (`width_factor 3.0`) |
| Normalization | **Causal per-patch** loc/scale (Welford running stats in fp64) + `asinh` squash; known-future covariate rows use whole-row instance stats; binary rows skip the squash |

### Decoupled Horizon Forecasting (DHF)

The signature mechanism. The token stream is `[Enc ; Dec]`:

- **Enc tokens** embed observed context patches, attend causally (never to the horizon).
- **Dec tokens** are *learned forecast-query parameters* (one shared `forecast_query`
  vector expanded per horizon patch), not re-encoded context. Each decoder token reads the
  full valid context plus its own causal decoder chain — so horizon length never eats into
  context masking, and every observed value is both a forecast target and context for
  later forecasts during training.
- `block_size = 32` patches (1,024 steps) is the trained decode block; the
  `TwoStreamMask` skips the always-empty context→horizon quadrant with separate SDPA calls.

### Role-aware covariate framework

Each row carries a role: `ROLE_TARGET`, `ROLE_PAST_COV`, `ROLE_KNOWN_COV` (`model.py`).

- Covariate rows **never read** target rows, and known-future rows can't see causal rows —
  enforced by `variate_firewall` masks, so no future information leaks back.
- Only known-future covariate rows get horizon values; their encoder is **bidirectional**
  within the row (non-causal keys), while target/past rows stay causal with a blank horizon.
- `supports_known_covariates` is derived from the layer schedule — a known covariate's
  future must be able to reach a target through `time → (time|variate)` op chains.
- Categorical covariates are **target-encoded** per series (`covariate_encoding.py`):
  smoothed per-category mean of the forward-filled target `(mean + sum_c)/(1 + count_c)`;
  NaN is its own category; unseen categories map to the series mean. Multivariate targets
  receive raw codes.
- {0,1}-valued known covariates are detected and treated as indicator rows (no asinh).

### Decoding & normalization details

- Horizons beyond 1,024 steps decode **block-autoregressively**: each block's median is
  fed back as context (covariate rows get their real future values, past rows blank);
  extreme fed-back medians (≥1e30) are zeroed.
- **Advancing refine frame**: each predicted patch inside a block is re-denormalized with
  Welford statistics folded over the context plus the block's earlier predicted medians —
  matching how the model was trained (`advancing_block_frames`, fp64 Hillis-Steele scan).
- Quantile realism clamps: forecasts capped to `[min − k·s, max + k·s]` of context
  (`quantile_real_cap_k=1e4`); `clamp_nonfinite` rescues sinh overflows.
- **Clampsym test-time augmentation** (on by default): (a) *symmetric averaging* — forecast
  `x` and `−x` (all covariates negated too), reflect and average — needs symmetric quantile
  levels; (b) *non-negative clipping* — clamp at 0 when all observed context ≥ 0.

## 3. Training (from the arXiv report)

- **Stage 1 — pretraining** exclusively on a large **synthetic** corpus: univariate signals
  plus structured multivariate dependencies.
- **Stage 2 — post-training** on a mix of **real + synthetic** data with extended context.
- Every observed value acts as both forecast target and context (DHF), which densifies the
  training signal without future leakage.

## 4. API surface

```python
forecaster = TimestralForecaster.from_pretrained("mistralai/Timestral-209M", device="cuda")
fc = forecaster.forecast(
    context,                 # (B,V,T) | (B,T) | (T,), NumPy or torch; NaN = missing
    prediction_length=96,
    observation_mask=None,
    past_covariates=past,                  # (B,C,T)
    known_covariates=known,                # (B,C,T+H)
    categorical_past_covariates=...,       # numeric codes, target-encoded internally
    categorical_known_covariates=...,
    symmetric_averaging=True, clip_nonnegative=True,
)
fc.quantiles  # (B,V,H,21); fc.median; fc.quantile(0.9)
```

Deliberately minimal: NumPy/torch in, tensors out. No pandas, no dataset abstractions, no
AutoModel integration — `from_pretrained` takes a Hub id or a local `config.json +
model.safetensors` dir.

## 5. Detailed pros / cons

### Pros

1. **Accuracy density** — SOTA zero-shot at launch at 209M params; ~4× smaller than
   Chronos-3-large-class competitors.
2. **Deployability** — 4 deps, CPU-capable, safetensors; trivially auditable (~2K lines).
3. **Covariate support is architectural, not bolted on** — role masks, bidirectional
   known-covariate encoding, and the train-time guarantee that covariate futures reach
   targets. Few models do known-future covariates *inside* a causal design.
4. **Robust numerics** — fp64 Welford stats, fp32 quantile head, monotone head by
   construction, overflow clamps, extreme-feedback guards.
5. **Missing data is first-class** — `[value, missing]` patch channels + observation masks
   + `attend_missing_patches` handle gaps and late-starting series cleanly.
6. **Principled TTA** — symmetric averaging exploits the symmetric quantile grid for a
   real accuracy gain; nonneg clipping matches demand/count data.
7. **Interpretability-friendly** — pure-PyTorch reference implementation, readable masks.

### Cons

1. **No text conditioning** — no channel for natural-language event knowledge at all.
2. **No fine-tuning** — inference-only release; you take the checkpoints as they are.
3. **21 quantile levels**, tails only to 0.01/0.99 — weaker for extreme-risk use cases
   (VaR-style tails, rare-event peaks) than 103-level models.
4. **No aggregate (sum/max/min) head** — you must compose per-step quantiles yourself
   (statistically tricky: per-step quantiles don't compose into aggregate quantiles).
5. **Median-only feedback in block-AR decode** — long horizons condition on point
   estimates, so uncertainty compounds less faithfully than multi-path unrolling.
6. **Modified MIT weight license** — adds a third-party-rights clause; review for
   commercial redistribution.
7. **Target encoding of categoricals is univariate-only** — multivariate targets get raw
   codes, a rougher treatment.
8. **Ecosystem maturity** — no PRs accepted, minimal wrapper ecosystem, no HF
   `PreTrainedModel`/`pipeline` integration, no serving path beyond DIY.
9. **Cross-series learning limited to declared variate groups** — no batch-level
   cross-learning across unrelated series.

## 6. Domain fit analysis

| Domain | Fit | Why |
|---|---|---|
| Retail / demand forecasting | ★★★★★ | Known-future covariates (promotions, holidays, prices) are native; nonneg clip suits unit demand; categorical covariates (SKU, store) handled |
| Energy / load & price | ★★★★★ | Long 32K context captures seasonal history; calendar/weather known-future covariates; strong on GIFT-Eval which is energy-heavy |
| Finance / trading signals | ★★★★☆ | Quantile outputs suit risk; but 0.01 tail limit and no aggregate head constrain VaR-style use |
| Web traffic / product metrics | ★★★★★ | Event spikes handled; known-future covariates for campaigns; CPU inference cheap at scale |
| IoT / sensor / telemetry | ★★★★☆ | Missing-data machinery is strong; multivariate joint forecasting fits sensor arrays; no text channel for maintenance logs |
| Healthcare / epidemiology | ★★★★☆ | Irregular/missing observations supported; smaller quantile set adequate |
| Manufacturing / quality | ★★★★☆ | Multivariate + covariates; but no NLP for shift/maintenance notes |
| Anomaly-heavy ops data | ★★★☆☆ | Detects quantile bands but no anomaly-detection API; asinh squash helps heavy tails |
| Very long horizons (>1K steps) | ★★★☆☆ | Block-AR works but median feedback accumulates drift |

## 7. TL;DR

Timestral-209M is the **lean accuracy leader**: a clean, causal, covariate-native patch
transformer that delivers SOTA-at-launch zero-shot probabilistic forecasting with a minimal
footprint. Its gaps are text conditioning, extreme tails, aggregate forecasts, and
fine-tuning — all of which Chronos-3 addresses, at ~7× the size.

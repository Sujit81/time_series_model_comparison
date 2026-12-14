# Chronos-3 — Detailed Technical Report

> Source studied: full clone of [amazon-science/chronos-forecasting](https://github.com/amazon-science/chronos-forecasting)
> (`/tmp/chronos-forecasting`), HF model cards (`amazon/chronos-3-large` config + card),
> repo docs and the text subsystem source.
> Focus: **chronos-3-large (1.5B)**, the largest checkpoint. Released December 6, 2026.

## 1. Overview

Chronos-3 is Amazon's third-generation time series foundation model, in five sizes
(tiny 25M / mini 46M / small 156M / base 473M / large 1.5B). It is an **encoder-only**
patch transformer for zero-shot univariate, multivariate and covariate-informed
probabilistic forecasting, and the first Chronos that can be **steered with natural
language** — a trained conditioning channel, not a prompt trick. Even chronos-3-tiny
beats Chronos-2; Amazon claims SOTA on fev-bench, GIFT-Eval and TIME.

### Model family

| Checkpoint | Params | File size | Target hardware |
|---|---|---|---|
| chronos-3-tiny | 25M | 49.5 MB | Fastest CPU; edge |
| chronos-3-mini | 46M | 92.9 MB | Edge / few-core CPU |
| chronos-3-small | 156M | 311 MB | Many-core CPU; GPU throughput |
| chronos-3-base | 473M | 947 MB | GPU; ~half the cost of large |
| **chronos-3-large** | **1.5B** | **3.02 GB** | GPU; best accuracy |

## 2. Architecture (from `config.json` + `chronos3/` source)

| Component | chronos-3-large |
|---|---|
| Encoder blocks | 36 — each = TimeSelfAttention → GroupSelfAttention → FeedForward, pre-norm residual |
| d_model / heads / d_kv / d_ff | 1536 / 24 / 64 / 6144 (SiLU MLP) |
| Patching | `input_patch_size = output_patch_size = 16`, stride 16; NaN-padded left |
| Patch embedding | `[time-encoding ‖ values ‖ observed-mask]` (3×16) → ResidualBlock → d_model |
| Positions | RoPE on even dim pairs (time); **SeriesPhase** — a learned per-series phase rotation on odd pairs for group attention |
| Attention | QK-norm, **no 1/√d scaling** — replaced by length-scaled softmax `log(n)/log(ref)` gains per head (refs: 129 keys time-axis, 16 keys group-axis) |
| `[REG]` token | Learned register token appended after context patches |
| Normalization | Per-series **InstanceNorm** (nan-mean/std) + arcsinh; float32 residual stream under fp16 loads |
| Quantile head | ResidualBlock → `16 × 103` per forecast patch; non-crossing via median ± cumsum of softplus increments scaled by standard-normal quantile gaps / ln 2 |
| Aggregation head | 2-layer head forecasting quantiles of **sum / max / min** over arbitrary step masks of the horizon |
| Text layers | `TextPrefix` projector, `FrameToken`, `ScaleHints`, learned no-text token + 11 statement-tag embeddings (see `chronos3_text_integration.md`) |
| Quantiles | 103 levels, 0.001 … 0.999 |
| Context | 32,768 steps (2,048 patches); `time_encoding_scale = 8192` |
| Horizon | `max_output_patches = 64` × 16 = 1,024 steps per pass |

### Group attention & cross-learning

- `group_ids` mark rows belonging to the same task (targets + covariates of one series).
  Group attention runs **across the batch axis at each time position**, turned by
  `SeriesPhase` — a rotary encoding of each row's own spectral signature — so related
  series share information without leaking position alignment.
- `cross_learning=True` (default) sets every row in the *batch* to one group: forecasts
  borrow strength across unrelated series. `False` = per-item groups, faster, slightly
  less accurate. Singleton groups skip the group-attention machinery entirely.

### Long-horizon unrolling

Beyond 1,024 steps, the pipeline unrolls **9 quantile paths** (q0.1–q0.9) — each path
feeds a different interpolated quantile back as context, and the paths' outputs merge via
probability-mass-weighted quantiles. Known-future covariates replace their forecast
values in the rolled context. This is richer than single-point (median) feedback: the
uncertainty distribution propagates, not just the center.

### Inference-time enhancements (pipeline defaults)

| Flag | Effect |
|---|---|
| `symmetric_averaging` | Average forecast with negated forecast of −x (skipped when min==0, with text, aggregation) |
| `trend_differencing` | Trending series (R²≥0.7 least-squares or running totals) also forecast on first differences, averaged; auto-on for daily+ `predict_df` |
| `context_upsampling` | Series ≤1,024 steps upsampled 4×, forecast, averaged back — big win on short histories |
| `clip_nonnegative` | Clamp at 0 for all-nonneg contexts |
| `snap_integers` | Round forecasts for integer-valued series (count data) |
| `nan_context_fallback` | All-NaN contexts forecast 0 |

### GPU optimizations

Fused Triton `qk_finish` kernel (norm + logn gain + rotary in one pass, torch≥2.14 Linux
GPU), last-block sparse querying (`num_output_positions`), `torch.compile` support with
duck-shape patching, eager fallback for batch-1. `CHRONOS3_FUSED=0` disables fused paths.

## 3. Training

- Mix of **real-world + synthetic** data (see `TRAINING_DATA.md` in the HF repo).
- Quantile loss over all horizon steps and levels; steps with a known future covariate or
  missing target are masked out of the numerator but still counted.
- Aggregation head trained jointly (`aggregate_loss` on masked sum/max/min targets).
- Text checkpoints trained against a fixed statement grammar + Qwen3 embeddings
  (`text_version: 1`); rows without text see a learned no-text token, so one checkpoint
  serves both modes.
- Fine-tuning: **not supported** at release (`fit()` raises), announced "coming soon".

## 4. Benchmarks (official card, skill % vs Seasonal Naive)

| Model | fev-bench SQL | GIFT-Eval WQL | TIME WQL | fev MASE | GIFT MASE | TIME MASE |
|---|---|---|---|---|---|---|
| chronos-3-large | **53.5** | **56.9** | **48.5** | **43.0** | **36.3** | **38.5** |
| chronos-3-base | 53.1 | 56.4 | 48.4 | 42.6 | 35.6 | 38.4 |
| chronos-3-small | 52.6 | 55.9 | 48.1 | 41.9 | 34.9 | 37.9 |
| chronos-3-mini | 51.2 | 54.9 | 47.2 | 40.3 | 33.6 | 37.0 |
| chronos-3-tiny | 49.9 | 53.8 | 46.3 | 38.8 | 32.3 | 36.1 |
| chronos-2 | 47.3 | 51.5 | 44.4 | 35.5 | 30.2 | 33.8 |

Large vs base gap is small (~0.4–0.7 pt); the family is tightly stacked.

## 5. API surface

```python
pipeline = Chronos3Pipeline.from_pretrained("amazon/chronos-3-large", device_map="cuda")
pred_df = pipeline.predict_df(
    df, future_df=future_df,           # long-format pandas; extra cols = covariates
    prediction_length=24,
    quantile_levels=[0.001, 0.1, 0.5, 0.9, 0.999],
    target=["sales", "orders"],        # multivariate
    aggregation="max",                 # optional sum/max/min over horizon
    text=forecast_texts,               # optional, from Translator
)
```

Three input layers: tensors/arrays/dicts (`predict`), long-format pandas (`predict_df`),
fev tasks (`predict_fev`). Also `embed()` for encoder embeddings, `compile()` for
`torch.compile`, S3 checkpoint loading. HF-native `PreTrainedModel` + registered
`AutoConfig("chronos3")`.

## 6. Detailed pros / cons

### Pros

1. **Text conditioning exists and is deep** — trained text tokens, learned tags, position
   rows, scale hints, frame token, bounds; the only major TSFM with this (full analysis:
   `chronos3_text_integration.md`).
2. **Fully Apache-2.0** — weights and code, no redistribution concerns.
3. **103 quantiles to 0.001/0.999** — best tail coverage in class; non-crossing enforced
   at eval by `cummax` even after interpolation-free decode.
4. **Native aggregate forecasts** — calibrated quantiles of horizon sum/max/min, a task
   per-step quantiles cannot express.
5. **Cross-learning** — batch-level information sharing measurably helps; unique among
   comparable TSFMs.
6. **Polished inference stack** — upsampling, trend differencing, symmetric averaging,
   integer snapping, all toggleable; sane pandas-native defaults.
7. **Rich unrolling** — 9-path quantile feedback propagates uncertainty on long horizons.
8. **Engineering depth** — fused kernels, sparse last-block queries, compile support,
   deterministic-fallback paths, extensive test suite.
9. **5 sizes** — one family from 49 MB edge to 1.5B max-accuracy.

### Cons

1. **GPU effectively required** at base/large; heavy dep stack (transformers 5.x,
   accelerate, einops, pandas).
2. **Text mode disables major features**: cross-learning, aggregation, symmetric
   averaging, trend differencing, upsampling — and caps horizons at 1,024 steps. You trade
   the inference toolkit for conditioning.
3. **Text requires an external LLM** — Bedrock Converse (Claude-tested); adds cloud
   dependency, per-item LLM cost/latency, and a failure class (`ForecastTexts.failures`).
   Non-Bedrock LLMs need a custom `Translator` subclass.
4. **Fixed statement grammar** — the model understands only 11 trained statement types;
   free text that doesn't map is dropped (`unplaced_events`), and bad translations can make
   forecasts *worse* (the system prompt itself warns of this).
5. **Encoder-only cost** — 2,048 context tokens/series plus group attention across the
   batch; memory grows fast with cross-learning at large batch sizes.
6. **No fine-tuning yet**; no NumPy-free lightweight path — pandas is core to `predict_df`.
7. **1.5B is 7× Timestral-209M** for benchmark deltas that Amazon states over Chronos-2,
   not over Timestral — accuracy-per-param likely favors Timestral.
8. **Text versioning coupling** — `text_version` must match between translator, library
   and checkpoint; stale translations hard-fail.
9. **Series-phase group attention is opaque** — correctness of cross-series mixing is
   hard to audit; text+padding edge cases live in subtle config switches
   (`anchor_skips_unobserved_rows`).

## 7. Domain fit analysis

| Domain | Fit | Why |
|---|---|---|
| Retail / promotions / assortment | ★★★★★ | Text steering shines (promos, holidays); known-future covariates; aggregate head → revenue totals; integer snapping for units |
| Cloud / ops / capacity | ★★★★★ | The reference example is literally failover traffic returning; peak (`max`) forecasts for capacity; event text for deploys/maintenance |
| Energy / utilities | ★★★★★ | Top GIFT-Eval scores; weather known-future covariates; tail quantiles for grid stress |
| Finance / risk | ★★★★☆ | 0.001–0.999 tails + aggregate sums; still zero-shot only (no fine-tune to your market yet) |
| Supply chain / logistics | ★★★★★ | Text for disruptions/lead-time changes; aggregates for total demand; cross-learning across SKUs |
| Healthcare / demand planning | ★★★★☆ | Probabilistic + covariates; text for policy/calendar events; pandas workflow fits analysts |
| Marketing / MMM-style | ★★★★☆ | Scenario text ("campaign starts June 1") is the designed use; needs translation step |
| IoT edge / embedded | ★★★☆☆ | Only tiny/mini fit; text encoder (0.6B) won't; use small sizes |
| Very long horizons | ★★★★☆ | 9-path unrolling is the strongest long-horizon decode here, though quality still degrades past trained horizon |
| Regulated/auditable stacks | ★★★☆☆ | Apache-2.0 helps; but LLM-in-the-loop text adds a nondeterministic dependency |

## 8. TL;DR

chronos-3-large is the **full-featured flagship**: encoder-only, 103-quantile,
cross-learning, aggregate-forecasting, text-steerable — Apache-2.0 throughout. You pay in
size (1.5B), GPU requirement, dependency weight, and a text pipeline that is powerful but
externally dependent and mutually exclusive with several of its own best inference features.

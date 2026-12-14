# Chronos-3 Natural Language Understanding — Implementation Analysis

> How deeply is "steering with text" actually integrated into Chronos-3? Analysis of the
> complete text subsystem: `src/chronos/chronos3/text/` (translation, encoding, position
> rows, Bedrock client), `text_layers.py`, and the model's forward path.

## 1. Executive answer

**Level of implementation: production-grade and architecturally native — but deliberately
narrow.** Chronos-3 does not "understand" free-form language. It was *trained* to read a
fixed grammar of 11 statement types, delivered as embedded prefix tokens plus auxiliary
channels (position covariates, scale hints, bounds, a frame token). Free text reaches the
model only after a separate LLM translates it into that grammar. The integration inside the
transformer is real and deep — text tokens attend in every layer from position one before
the context — yet the semantic surface is a curated schema, not open NLU.

## 2. The pipeline end-to-end

```
user text  ──(A)──▶  LLM Translator (Bedrock, tool-use JSON)
                   │   ForecastTexts { freq, prediction_length, items → Statements }
                   ▼
           _build_item_text(): per row → anchor sentence + prose,
                                position_rows (0/1 covariates), tags, hints, bounds
                   │
                   ▼  (B)
           Chronos3TextEncoder (Qwen3-Embedding-0.6B)
                   │   pooled embeddings + scale_hints + row_tags = Chronos3TextInputs
                   ▼  (C)
           Chronos3Model.forward(text=...)
             [task token | text tokens | frame token | series tokens]
             every encoder layer attends over the prefix
                   │
                   ▼  (D)
           decode → quantile_preds → floor/ceiling clip (from statements)
```

### (A) Translation — the actual "NLU" (outside the model)

- `Translator.translate_df` (abstract) → shipped impl: `BedrockTranslator` (boto3 Converse
  API, tool-use, prompt caching; evaluated with Claude Opus/Haiku 5.5, GPT-6.1-sol,
  gpt-oss-120b, GLM 5). One LLM call **per item**, parallel via thread pool, `max_attempts`
  retries, per-item failure capture.
- The LLM receives: column names, step-index ruler with dates, per-column context
  statistics (mean/std/level — *not* raw values), known-future covariate values per
  forecast step, and the user's text fields — then answers with a tool call conforming to
  a JSON schema.
- The system prompt (`text/prompts/v1/system.md`, ~500 lines) is the sophistication
  centerpiece: a claim-list procedure (KEEP/DROP), hedging rules, one-type-per-event
  mapping table, direction reasoning, quantity surfacing (size/level/pin/rel/pct/abs),
  episode placement counting from the forecast start. It is essentially a **formal
  compiler spec** from prose to schema, with `unplaced_events` as the escape hatch.
- Output: `Statement(type, sentence, variate, episodes, period_steps, lows, value_hints,
  floor, ceiling)` — 11 types: `spike, jump, level_shift, mean_trend, volatility_regime,
  volatility_burst, periodic_volatility, seasonality, amplitude_trend, censor, waypoint`.
- `ForecastTexts` is serializable/inspectable/editable and **window-validated** —
  `check_window` rejects reuse across changed freq, horizon, or item cutoffs (statements
  index steps relative to the cutoff).

### (B) Encoding — text → model inputs (`encoding.py`, `text_layers.py`)

Four distinct conditioning channels are built per row:

1. **Text tokens.** Each row's text = `"This is variate <variate_i>."` + statement
   sentences (ratios normalized, e.g. "3x"→"3.0x"). Embedded by **Qwen3-Embedding-0.6B**
   with a fixed instruct prefix, last hidden layer, pooled as: mean over the anchor
   sentence + segment means of the rest → ≤ `max_series_tokens=41` slots (series) /
   `max_position_row_tokens=7` (marker rows). Each slot is projected `1024 → d_model`
   through `TextPrefix.projector` (ResidualBlock). Empty slots and textless rows get a
   learned **no-text sentinel token** — so a single checkpoint serves both modes.
2. **Position rows.** Every statement also becomes an extra **0/1 (or ±1) series row**
   appended as a known-future covariate (`_position_rows.py`): episodes→1-spans;
   `jump`→first step only; `censor` w/o episodes→all-ones; `seasonality`→a **cosine wave**
   (+1 highs, −1 lows, extended by period across the window, ≤3 peaks past the cutoff).
   Position rows skip instance norm and carry a **learned tag token** for their statement
   type (`num_row_tags=11`), with text `"This is <marker_k> of <variate_j>."`. This is the
   *temporal grounding* channel: the model sees **where/when**, not just **what**.
3. **Scale hints.** Raw magnitudes the text states (e.g. "rises to ~4,000") →
   `ScaleHints` adjusts the row's instance-norm scale: if the farthest hint lies >10
   scales from the level, rescale so it sits 3 units away — the forecast *can reach* the
   stated magnitude.
4. **Frame token.** One token per row from `(loc, scale)` plus std/IQR of the last
   1/2, 1/4, 1/8 context windows — tells the model the series' units/regime so stated
   sizes land on the right scale.
5. **Bounds.** `floor`/`ceiling` per episode post-clip the output quantiles — hard
   constraints enforced *outside* the model in `predict_df`.

### (C) Inside the transformer (`model.py::_prepend_text_tokens`)

- Prefix layout per row: `[task token | text slots | frame token | context patches |
  REG | future patches]`.
- Text tokens are placed **one position before the group's first observed context patch**
  (`_first_observed_position`, group-min over rows) — so the conditioning doesn't depend
  on batch left-padding; `anchor_skips_unobserved_rows` governs edge cases.
- Every layer's time-attention and group-attention read the prefix like any other token —
  text conditioning is **in the attention path**, not a gated add-on. The last encoder
  block computes outputs only at forecast positions (`num_output_positions`) for speed.
- A text checkpoint *always* adds task + frame tokens (learned no-text fills textless
  rows) — text is part of the trained forward, not an optional branch.

### (D) Restrictions when text is used (`pipeline.py`)

| Feature | With text |
|---|---|
| `prediction_length` | ≤ 1,024 (no unrolling — rolled steps wouldn't re-read text) |
| `cross_learning` | forced off (would mix items' text) |
| `symmetric_averaging`, `trend_differencing`, `context_upsampling` | off (text describes the series as-is) |
| `aggregation` | unsupported (aggregation head never trained with text) |

## 3. Assessment

**What it is:** a *semantic conditioning* system — text → structured events → multi-channel
tokens the forecaster was explicitly trained to consume. The cleverest parts are temporal
(position rows as known-future covariates) and quantitative (scale hints + frame token in
the series' own units) — they solve exactly where text-to-numbers integration usually fails
(place and magnitude).

**What it is not:** general NLU. No instruction following, no Q&A, no reasoning over the
text at inference — the embedding model just maps trained sentence forms to vectors. All
interpretation happens upstream in the translator LLM.

**Maturity level:** high for a v1 feature — versioned grammar (`text_version`), failure
accounting, window validation, editable serialized translations, permissive no-text
fallback. Its practical limits are the Bedrock dependency, per-item LLM cost, grammar
coverage (anything outside the 11 types is dropped), and the feature lockouts above.

**Fit:** best where events are known but absent from history — promotions, holidays,
outages/failovers, policy dates, scenario planning. Timestral has nothing comparable;
its only channel for the same knowledge would be hand-built known-future covariates —
which is also exactly what Chronos-3's position rows are under the hood, just
LLM-generated and semantically tagged.

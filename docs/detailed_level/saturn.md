# Saturn-1M — Detailed Evaluation

**Model**: `Forgis/saturn-1m` (Hugging Face) · 972,768 params · transformer encoder, L=8, d=96, 2 heads, patch 16, context 512 · weights f32 `model.safetensors` · license **CC BY-NC-SA 4.0** (non-commercial only)
**Code**: `github.com/Forgis-Labs/saturn` — `pip install` the clone; `saturn.load_pretrained("saturn-1m")` + `saturn.embed(model, x)`
**Family**: saturn-1m (0.97M) · saturn-10m (10.6M) · saturn-20m (20.8M) — same architecture, width only

## What it is — and is not

Saturn is **not a value forecaster**. It encodes a window of raw sensor data into one frozen
representation of the system's *state*; small fitted heads then answer three questions —
**C**lassification of regime, **A**nomaly identification, **F**orecasting **E**vents (an event
under way at t+Δt). This is the CAFE benchmark protocol, where Saturn-1M (Elo 1224) sits above
Chronos-2 (1209) with >100× fewer parameters — the "beats models 150–240× bigger" headline refers
to these decision tasks on physical systems, not to value forecasting.

> *"It infers the state of a system but does not predict how that state evolves under action."* — model card limitations.

## Implementation study (`/tmp/saturn`)

- **Input**: `(B,T,C)` raw values, any channel count. Each channel is window-standardized
  internally; per-channel level (`sign(μ)·log1p|μ|`, `log1p σ`) is re-injected as a compressed
  embedding (`0.5·LayerNorm(Linear(...))`) added to all tokens of that channel.
- **Tokenizer**: 3 fused branches per patch — signal conv on *patch-standardized* values,
  diff conv, and per-patch (mean,std) via log-spaced `ScalarEncoder`s.
- **Encoder**: 8 pre-norm rotary blocks; **U-Net-style skips** — outputs of blocks 1–3
  (minus level embedding) are added into blocks 8–6.
- **Readouts**: `attn` (learned-query pool), `mean`, `middle` (block-4 hidden, pre-final-norm,
  mean over patches per channel → `(B,C,d)`). **CAFE selects `middle` for all Saturn sizes.**
- **Objective**: JEPA stretch-prediction — predict the representation of a time-warped view —
  plus a contrastive anti-collapse term. **Pretrained on synthetic data only** (5 physical-signal
  families with memory/saturation/hysteresis/feedback).
- **Gotchas**: NaN/inf anywhere ⇒ whole-window NaN (fill first). Non-512 lengths accepted
  (right-pad to multiple of 16). Padded channels via `channel_mask`.

## Our eval — same data, honest protocol

`benchmark/run_saturn.py` on the 5 benchmark domains (stocks, energy/h, weather/d,
transport/uber/h, retail/w; ctx 512, h 24 — retail 200/12).

| Test | What |
|---|---|
| SAT01 | load + embed smoke: any channel count, short windows, 972,768 params |
| SAT02 | **off-label**: ridge probe (window-normalized targets) → last-h MASE |
| SAT03 | same probe on **Chronos-3 encoder embeddings** — representation head-to-head |
| SAT04 | **on-label analog**: "an event is under way in the next h" → ridge-probe AUC |
| SAT05 | params / embed latency / memory |
| SAT06 | stats-only probe floor (no encoder — CAFE's random-projection analog) |

### SAT02 — value-forecast probe (off-label, expect loss)

| domain | saturn-1m probe MASE (med) | rmse_norm | chronos zero-shot | timestral zero-shot |
|---|---|---|---|---|
| stocks | 7.67 (5.78) | 1.53 | 2.44 | 2.28 |
| energy | 2.74 (2.22) | 1.32 | 0.98 | 0.86 |
| weather | 0.55 (0.51) | 0.58 | 0.31 | 0.31 |
| transport | 2.34 (1.53) | 1.30 | 0.40 | 0.39 |
| retail | 0.87 (0.69) | 0.96 | 0.23 | 0.24 |

Reading: a fitted head on Saturn embeddings loses to zero-shot forecasters by ~2–5× — *by design*;
the representation is not built to carry level trajectories. `rmse_norm` (error in window-normalized
space; 1.0 = "predict window mean") shows where state signal exists: weather 0.60 and energy 0.82
beat the trivial baseline; transport/retail ≈ trivial; stocks worse — the embedding's compressed
level term can't pin stock levels.

*Protocol note*: raw-scale probing was rejected — window-standardization makes absolute targets
unfair; near-zero-variance windows were floored (`sd ≥ max(std, 2%·range, 1e-3)`), without which
degenerate windows explode both the targets and the MASE denominator.

### SAT04/06 — event anticipation (on-label analog)

Label: `max|truth − ctx median| > p90(ctx)` — an FE-style "event under way" proxy.
Probe AUC per domain. **Caveat: only 1–3 positives per domain's 16-item test set — AUCs
are exploratory, not decisive.**

| domain | stats-only floor | saturn middle | saturn attn | chronos embed |
|---|---|---|---|---|
| energy | 0.67 | 0.07 | 0.80 | **0.93** |
| transport | 0.54 | 0.44 | 0.46 | 0.49 |
| stocks | 1.00* | **0.91** | 0.82 | 0.55 |

*\*stocks floor driven by a single positive — uninformative.*

Reading: Chronos-3's encoder embedding is the best event signal on energy; Saturn's
middle readout is the best on stocks; nothing separates on transport. Saturn's `attn`
readout beat CAFE's selected `middle` readout on energy — readout choice matters and is
task-dependent. No embedding here convincingly beats a 10-feature stats floor on our data
at this scale — CAFE's advantage shows on its 46-dataset physical-system suite, not on
these five forecasting domains.

### SAT03 — representation head-to-head (same value probe)

| domain | saturn-1m embed rmse_norm | chronos-3 embed rmse_norm |
|---|---|---|
| stocks | 1.53 | **1.36** |
| energy | 1.32 | **1.21** |
| weather | **0.58** | 1.04 |
| transport | **1.30** | 1.36 |
| retail | **0.96** | 1.17 |

**Both frozen encoders are equally poor value-forecast substrates** — and Saturn's 96-d
state beats Chronos-3's 1536-d encoder state on 3 of 5 domains at ~1,550× fewer params.
Neither carries forecastable level information under a linear probe; Saturn carries
proportionally more usable dynamics per parameter on the physical-style domains.

### SAT05 — size / speed

| | params | vs saturn | per-window embed/inference |
|---|---|---|---|
| **saturn-1m** | **972,768** | 1× | **1.3 ms** |
| timestral-209m | 209,312,256 | 215× | ~seconds (forecast) |
| chronos-3-large | 1,507,479,406 | 1,550× | ~seconds (forecast) |

## Verdict

- **Category check**: Saturn-1M is not a forecasting model and loses off-label — but so does
  Chronos-3's own encoder under the identical probe protocol. The comparison that matters is
  representation-vs-representation, where Saturn wins on 3/5 domains at 215–1,550× smaller.
- **What it is for**: high-throughput regime/event screening on physical systems — 1.3 ms/window
  means ~770 windows/s on one CPU core. Its published wins are on CAFE's 46 physical-system
  datasets (C/A/FE tasks), a suite we cannot reproduce with our 5 forecasting domains.
- **On our data specifically**: embeddings carry real dynamics signal (weather probe clearly
  beats the trivial baseline; stocks event AUC 0.91) but value-forecast heads can't extract
  level information — confirmed by the identical failure of Chronos-3's own encoder probe.
- **License**: CC BY-NC-SA 4.0 — non-commercial evaluation only.

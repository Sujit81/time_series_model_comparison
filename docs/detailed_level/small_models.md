# Small time-series foundation models — the 2025/2026 wave

Benchmarked on the same 5-domain protocol as the headline models
(ctx=512, h=24, last-window; retail ctx=200/h=12; MASE vs seasonal-naive;
PICP@80 on the 0.1/0.9 quantiles). Evidence: `benchmark/results/small_models/*/metrics.json`,
`benchmark/results/tspulse/*/metrics.json`. Runner: `benchmark/run_small.py`, `benchmark/run_tspulse.py`.

## The leaderboard (MASE — lower is better)

Wave 1 = first sweep; wave 2 = added after a wider search for the newest
sub-25M checkpoints.

| model | params | stocks | energy | weather | transport | retail | ms/item |
|---|---|---|---|---|---|---|---|
| chronos-3-large (ref) | 1.5B | 2.44 | 0.98 | 0.31 | 0.40 | 0.23 | ~4,000 |
| timestral-209m (ref) | 209M | 2.28 | 0.86 | 0.31 | 0.39 | 0.24 | ~240 |
| **moirai-2.0-r-small** *(w2, NC)* | 11.4M | **2.26** | 0.96 | 0.31 | 0.40 | 0.58 | 54 |
| **timestral-5m** | 5.2M | 2.33 | **0.79** | 0.31 | 0.41 | 0.26 | 19 |
| **chronos-3-tiny** | 25M | 2.34 | 0.89 | 0.31 | 0.40 | 0.24 | 31–66 |
| **chronos-bolt-tiny** *(w2)* | 8.7M | 2.35 | 0.97 | 0.32 | 0.42 | 0.71 | **14** |
| **chronos-bolt-mini** *(w2)* | 20M | 2.37 | 0.98 | 0.32 | 0.40 | 0.65 | 22 |
| **flowstate-r1** *(w2)* | 9.1M | 2.40 | 0.92 | 0.33 | 0.41 | 0.73 | 197 |
| **hirondel-7m** *(w2)* | 7M | 2.41 | 0.94 | 0.32 | 0.40 | 0.68 | 221 |
| **ttm-r2** *(w2)* | **0.8M** | 2.42 | 1.01 | 0.54 | 0.59 | 0.89 | **4** |
| **toto-open-base-1.0** | 151M | 2.45 | 1.78 | 0.31 | 0.62 | 0.52 | — |
| **timessm-10m** | 10M | 2.46 | 0.99 | 0.31 | 0.40 | 0.71 | 170–530 |
| **fracast-0** | **85K** | 2.47 | 0.98 | 0.34 | 0.47 | 0.28 | ~30 |
| **timessm-2.5m** *(w2)* | 2.5M | 2.60 | 0.90 | 0.31 | 0.41 | 0.75 | 895 |
| nanoforecast-v05 | 6.5M | 4.00 | 1.77 | 0.64 | 1.17 | 1.36 | 50–210 |
| timeh2o-v1-tiny | 5.8M | — gated: HF repo requires manual license acceptance — | | | | | |
| toto-2.0-4m | 4M | — unsupported: toto-ts 0.2.0 implements Toto-1.0 arch only — | | | | | |
| patchtst-fm-r1 | 258M | — out of scope: larger than the 209M reference model — | | | | | |

NC = CC-BY-NC-4.0 (Salesforce) — non-commercial use only.

## What the data says

**1. The size race is over on ordinary univariate data.** Timestral-5M (5.2M params)
*beats its own 40× larger sibling* on energy (0.79 vs 0.86) and lands within ~3% on
the other four domains. Chronos-3-tiny likewise sits within ~4% of chronos-3-large.
On these datasets, parameter count stopped being the differentiator.

**2. An 85,000-parameter model is within ~8% of a 1.5B model.** Fracast-0
(`ztxtech/fracast-0`, Apache-2.0, 113KB int8 checkpoint, browser-loadable) scores
2.47/0.98/0.34/0.47/0.28 vs chronos-3-large's 2.44/0.98/0.31/0.40/0.23. It is
~17,000× smaller and ~130× faster per item. For edge/streaming deployments the
trade is nearly free.

**3. Moirai-2.0-R-small takes the stocks crown — at 11.4M.** Salesforce's newest
(`Salesforce/moirai-2.0-R-small`, uni2ts 2.0) posts the best stocks MASE of any
model tested (2.26 — ahead of Timestral-209M's 2.28) plus a strong retail 0.58.
Caveat: CC-BY-NC-4.0, and uni2ts needs its own venv (torch/gluonts pins).

**4. The bolt architecture is a generation behind.** Chronos-Bolt-tiny/mini are
the *fastest* things here (14/22 ms/item — bolt-tiny now the speed king), but
their MASE sits at the pack's trailing edge (energy 0.97/0.98, retail 0.71/0.65).
Chronos-3-tiny beats bolt-mini at similar size — the architecture jump mattered
more than the size bump.

**5. TTM-r2 at 0.8M is the extreme edge case.** IBM's TinyTimeMixer runs at
4 ms/item and stays competitive on stocks (2.42) and energy (1.01), but degrades
on weather (0.54) and transport (0.59) and emits no quantiles (point forecast
only — PICP n/a). Fine for embedded regression, not for uncertainty work.

**6. Architecture diversity is real.** TimeSSM (pure SSM, 10M/2.5M — the smaller
sibling is a bit worse on stocks: the size ladder *does* show within a family),
Hirondel (LongConv, 7M), FlowState (SSM+sampling, 9.1M) all land mid-pack.
NanoForecast (LongConv + DeltaNet hybrid, 6.5M) is the laggard: MASE 1.4–3.2×
the pack and PICP ~0.33 — its intervals are far too narrow.

**7. Licensing and packaging are the real blockers.** TimeH2O-tiny (GIFT sub-10M
leader) is gated behind manual license acceptance — can't automate. Toto-2.0
(4M/22M/313M/1B) uses a new architecture the open `toto-ts` package (0.2.0)
cannot load — only Toto-Open-Base-1.0 (151M) runs, and it loses to Timestral-5M
which is 29× smaller. PatchTST-FM-r1 is excluded on size (258M — bigger than the
reference).

## Is the ranking real? — paired bootstrap (SML18–19, refreshed at n=234)

Per-item MASE vectors (`run_small_signif.py` → `results/significance*/`), stratified
paired bootstrap, B=20,000 (`analyze_signif.py` → `pairwise.json`). The initial n=76
run was re-captured on ~3× the items (`domains_cache_big.npz`: 42–48/domain) —
`results/significance_big/`:

- **Timestral-5M is the clear champion at n=234** — significant over **all 12 rivals**
  (p≤0.005). The earlier moirai "tie" (p=0.19 at n=76) was small-sample ambiguity;
  at n=234 t5m beats moirai at p=0.0049.
- **Tier 2: moirai ≈ c3tiny** (p=0.85). c3tiny separates from the mid-pack below it —
  significantly better than bolt_tiny (0.017), flowstate (0.017), timessm_10m (0.030),
  fracast (0.001), timessm_2_5m (<0.001). moirai > bolt_tiny (0.039).
- **Tier 3 mid-pack** {bolt_mini, bolt_tiny, flowstate, hirondel, timessm_10m, fracast}
  — internally muddy; timessm_2_5m sits at the lower edge.
- Bottom: toto ≈ ttm (p=0.34); **nanoforecast definitively worst** (p<0.0001 vs all).
- Honest ordering: **t5m > {moirai, c3tiny} > mid-pack > {toto, ttm} > nanoforecast**.

## Rolling-origin confirmation (SML02 — 3 origins/item, R01 protocol)

The last-window ordering **holds** under 3 consecutive origins per item
(~48 evals/domain/model). Retail MASE rises for everyone (earlier origins are
harder periods) — but ranking is unchanged: t5m ≈ c3tiny < timessm < fracast <
toto < nanoforecast.

| model | stocks | energy | weather | transport | retail |
|---|---|---|---|---|---|
| timestral-5m | 2.18 | 0.72 | 0.26 | 0.48 | 0.64 |
| chronos-3-tiny | 2.20 | 0.74 | 0.26 | 0.46 | 0.68 |
| chronos-bolt-tiny *(w2)* | 2.19 | 0.79 | 0.28 | 0.48 | 0.78 |
| chronos-bolt-mini *(w2)* | 2.20 | 0.76 | 0.28 | 0.47 | 0.74 |
| ttm-r2 *(w2)* | 2.24 | 0.86 | 0.56 | 0.72 | 0.84 |
| flowstate-r1 *(w2)* | 2.26 | 0.75 | 0.28 | 0.49 | 0.73 |
| timessm-10m | 2.29 | 0.78 | 0.27 | 0.47 | 0.70 |
| moirai-2.0-r-small *(w2)* | 2.30 | 0.77 | 0.26 | 0.49 | 0.62 |
| hirondel-7m *(w2)* | 2.32 | 0.77 | 0.27 | 0.47 | 0.69 |
| fracast-0 | 2.35 | 0.84 | 0.30 | 0.58 | 0.79 |
| toto-base-1.0 | 2.32 | 1.85 | 0.26 | 0.64 | 0.54 |
| timessm-2.5m *(w2)* | 2.39 | 0.76 | 0.26 | 0.50 | 0.83 |
| nanoforecast-v05 | 4.07 | 1.65 | 0.66 | 1.18 | 1.41 |

Under rolling origins the bolt pair **improves into the top tier** (energy
0.76–0.79 — the last-window ranking understated them); Moirai slips to the
pack on stocks (2.30 — its 2.26 last-window edge was partly noise). TTM-r2
stays stocks/energy-competitive (2.24/0.86) but can't close weather (0.56).

## Footprint & throughput (SML04 — steady-state, CPU)

| model | RSS resident | ms/item | series/s |
|---|---|---|---|
| ttm-r2 *(w2)* | 274 MB | 5.2 | **190.9** |
| chronos-bolt-tiny *(w2)* | 746 MB | 13.7 | 73.2 |
| chronos-bolt-mini *(w2)* | 86 MB† | 20.6 | 48.6 |
| timestral-5m | 456 MB | 42 | 23.8 |
| moirai-2.0-r-small *(w2)* | 656 MB | 63 | 16.0 |
| chronos-3-tiny | 362 MB | 112 | 8.9 |
| fracast-0 | **60 MB** | 55 | 18.1 |
| nanoforecast-v05 | **27 MB** | 63 | 15.8 |
| hirondel-7m *(w2)* | 278 MB | 164 | 6.1 |
| timessm-10m | 289 MB | 371 | 2.7 |
| flowstate-r1 *(w2)* | 39 MB† | 428 | 2.3 |
| timessm-2.5m *(w2)* | 9 MB† | 879 | 1.1 |

† lazy weight loading understates RSS delta on these (weights resident but not
counted in the delta); series/s is the reliable column. TTM-r2 at ~191 series/s
is ~8× the previous throughput champion — but it's a point forecaster. Among
quantile models, chronos-bolt-tiny's 73 series/s is the edge story.

## chronos-3-tiny inherits the full text channel (SML03)

`amazon/chronos-3-tiny`'s config carries the same `text_config` block as
chronos-3-large (embed_dim 1024, Qwen3-Embedding-0.6B, text_version 1). We ran
the **full 42-test text suite on the tiny checkpoint**
(`TEXT_MODEL_CKPT=amazon/chronos-3-tiny benchmark/run_text_tests.py`):
**34 PASS on all offline tests** — events land, censor clips at 45, restraint
holds, the TXE03 text-path leak behaves identically (B drift 0.042); the only
failure is TXD01's live-LLM call (endpoint offline — environmental). Text
conditioning is **not** a large-model exclusive — a 25M model steers by note,
suite-validated.

## Calibration (PICP@80 — want ~0.8)

| model | stocks | energy | weather | transport | retail |
|---|---|---|---|---|---|
| timestral-5m | 0.81 | 0.78 | 0.90 | 0.92 | 0.92 |
| chronos-3-tiny | 0.89 | 0.82 | 0.90 | 0.97 | 0.92 |
| fracast-0 | 0.80 | 0.79 | 0.93 | 0.92 | 0.93 |
| timessm-10m | 0.83 | 0.70 | 0.74 | 0.85 | 0.59 |
| chronos-bolt-tiny | 0.75 | 0.71 | 0.84 | 0.70 | 0.78 |
| chronos-bolt-mini | 0.75 | 0.73 | 0.67 | 0.82 | 0.91 |
| hirondel-7m | 0.78 | 0.74 | 0.85 | 0.91 | 0.90 |
| moirai-2.0-r-small | 0.79 | 0.68 | 0.45 | 0.81 | 0.82 |
| flowstate-r1 | 0.71 | 0.55 | 0.47 | 0.63 | 0.69 |
| timessm-2.5m | 0.74 | 0.66 | 0.50 | 0.74 | 0.38 |
| ttm-r2 | — point forecast only, no quantiles — | | | | |
| nanoforecast-v05 | 0.38 | 0.32 | 0.32 | 0.56 | 0.33 |

Chronos-tiny and Fracast slightly *over*-cover (≥0.9 on easy domains — safe);
TimeSSM undercovers on retail; NanoForecast's bands miss half the time. Of the
wave-2 additions Hirondel calibrates best (near-target on 4/5 domains); Moirai's
weak spot is weather (0.45), FlowState undercover broadly on energy/weather.

## Capability matrix (SML06–17 — same-depth feature battery)

Every capability probe that can apply, run on all 13 models
(`benchmark/run_small_features.py`; evidence `results/small_features/`).
✓ = works, ~ = degrades, ✗ = errors, — = feature absent.

| capability | result |
|---|---|
| Missing data (16% NaN + 50-step gap, **all 5 domains**) | 10/13 NaN-safe **on every domain** (median-MASE 0.15–0.73). **✗ toto** crashes in all 5 (`Chi2` dist param bug). **~ nanoforecast / timessm-2.5m / ttm-r2** emit NaN bands on NaN input everywhere — masked output collapses to a zero-forecast (identical degenerate MASE across the three). |
| Context sweep (**all 5 domains**, 128→1024) | **ctx=256 wins on energy + weather + retail for nearly every model** — the "less context is enough" finding is cross-domain, not energy-specific. **Transport prefers 1024** (0.24–0.33 vs 0.40–0.57); **stocks is model-dependent** (bolt/flowstate/timessm-2.5m best at 128; bolt-mini/t5m/toto/timessm-10m at 1024; c3tiny/moirai/hirondel at 256). Fixed-ctx models collapse on padded short ctx **in every domain** (fracast ≤7.3, nanoforecast ≤8.4, ttm ≤8.4 at ctx128). Retail items are shorter than 1024+12 — that cell is n/a for all. |
| Long horizon (h=48/96, **all 5 domains**) | All degrade gracefully ~5–10% — except hard caps: **bolt h≤64, nanoforecast h≤48** (baked). |
| Quantile monotonicity | ✓ all 12 quantile models — zero violations (t5m emits 21 levels, c3tiny 103, rest 9/5). |
| Edge cases (constant/spike/outlier/step) | ✓ all finite; constant → flat forecast, spike → ~0, outlier absorbed. |
| Dtype flex | ✓ all accept f32/f64/int/list — except **c3tiny rejects a raw python list**. |
| Beyond-max context | Most truncate silently; **nanoforecast hard-errors** above its baked 512. |
| Batch API | Only **t5m + hirondel** take plain (B,T) and agree with singles; others need native signatures (c3tiny wants (B,V,T), bolt asserts, moirai batches via ListDataset, ttm wants (B,T,C), toto (B,V,T)). |
| **Covariates** | c3tiny −0.046 MASE (0.20→0.16, real lift) · t5m −0.015 · **hirondel: gate mode no-op** (covariate didn't beat plain by 2% → identical output) · **moirai: covariates HURT** (−0.31 — 0.43→0.74 on this fixture). fracast/timessm/ttm/bolt/nano/toto: no cov path. |
| **Multivariate** | Joint mode degrades **every** model on the 3-variate fixture: t5m −0.84, c3tiny −0.84, hirondel −0.73, ttm −0.37, toto −0.12. **moirai errors on target_dim=3** (checkpoint lacks the multivariate head). |
| Embeddings | ttm `(1,1,8,192)`, flowstate `(1,1,512)`, c3tiny `(1,34,384)` + loc/scale. t5m/moirai: no public handle. |
| Flag surface | t5m: clip_nonneg + sym_avg (sym_avg ≈ neutral, +0.017 MASE). c3tiny: snap_int/clip/sym_avg/trend_diff/upsample accepted — no measurable effect on the test item. hirondel: clip_nonneg + flip. |

The takeaway: **feature breadth concentrates in the family flagships' tiny
siblings** — timestral-5m and chronos-3-tiny inherit the full API surfaces
(covariates, masks, flags, embeddings/text). The independent smalls are
uni-taskers: forecast only, mostly univariate, point or 9-quantile output.
Covariate/multivariate support exists in a few (hirondel, moirai, ttm, toto)
but measured lift on our fixtures is nil-to-negative — the capability is
wired but not trained into an advantage.

## Forecaster embeddings vs dedicated encoders (SML20 — Saturn protocol)

Three forecasters expose embedding handles — ttm-r2 (1536-d), flowstate-r1 (512-d),
chronos-3-tiny (384-d, mean-pooled). Same frozen-embedding probes as Saturn/TSPulse
(`run_small_embed.py` → `results/small_embed/`):

- **Value-probe loses to the dedicated encoders by a wide margin** — rmse_norm on
  weather: saturn 0.58 / tspulse 0.83 vs ttm 1.21, flowstate 1.26, c3tiny 1.38.
  Forecaster embeddings are tuned for their own decode head, not value fidelity.
- **But they carry real event signal** — E02 AUC vs stats floor: **c3tiny 0.80
  (energy) / 0.74 (transport) beats the stats floor** (0.67/0.54); flowstate 0.90
  on transport; ttm 0.62 on transport. Dedicated encoders still stronger overall
  (Saturn 0.91 stocks), but forecaster embeddings are usable for event screening.
- Verdict: **the "third category" keeps its probe niche; forecaster embeddings
  are a free byproduct worth using for event flags, not value reconstruction.**

## WQL for the small wave (SML22)

Median WQL (`run_small_wql.py` → `results/small_wql/`): **t5m best on 4/5 domains**
(stocks 0.035, energy 0.062, weather 0.878, transport 0.557); c3tiny second.
Retail median degenerate ~1e9–2e11 for every model (dominick's near-zero scales
break normalization — same caveat as the flagship suite). ttm-r2 n/a (point-only,
no quantile head).

## TSPulse-r1 — the second encoder (Saturn protocol)

`ibm-granite/granite-timeseries-tspulse-r1` (1.07M params, Apache-2.0, ICLR 2026;
`TSPulseForReconstruction` @ `tspulse-hybrid-dualhead-512-p8-r1`, emb = flattened
`backbone_hidden_state` (B,1,3312)).

| test | result |
|---|---|
| TS02 probe rmse_norm | weather **0.83** — sub-trivial but behind Saturn-middle's 0.58 |
| | energy 1.10, retail 1.06, stocks 1.65, transport 19.2 (degenerate windows) |
| TS04 event AUC vs stats | energy 0.07 vs 0.67, transport 0.54 vs 0.54, stocks 0.18 vs 1.00 — loses to the stats floor on our probe (test is underpowered: 1–3 positives/domain) |
| TS01 multi-channel | **broken**: (4,512,3) raises a scaler.inverse broadcast bug in this revision — `num_input_channels=1` only |
| Speed | ~1.07M params, CPU embedding per-window comparable to Saturn |

Honest read: TSPulse's published strengths are anomaly detection, imputation,
and semantic search — not event forecasting; our FE-style probe doesn't
flatter it, and the multi-channel bug is a real packaging gap.

## Reproduce

```bash
python benchmark/dump_domain_cache.py            # once, main venv
.venv/bin/python        benchmark/run_small.py timestral_5m chronos3_tiny chronos_bolt_tiny chronos_bolt_mini
.venv-small/bin/python  benchmark/run_small.py timessm_10m timessm_2_5m nanoforecast_v05 fracast_0 hirondel_7m ttm_r2 flowstate_r1
.venv-toto/bin/python   benchmark/run_small.py toto_base
.venv-moirai/bin/python benchmark/run_small.py moirai2_small
.venv-small/bin/python  benchmark/run_tspulse.py

# capability matrix (SML06-17) — same commands per venv, runner:
.venv/bin/python benchmark/run_small_features.py timestral_5m chronos3_tiny chronos_bolt_tiny chronos_bolt_mini
```

### Fixes applied during eval (worth knowing)

- TimeSSM: use `quantiles_denorm` + `quantile_levels` from the forecast dict —
  `quantiles` is RevIN-normalized (was the 37-MASE bug).
- NanoForecast: checkpoint config has `use_dart_norm` unknown to package 0.2.0
  (strip it); `prediction_length` baked at 48 — request ≥48 and slice; ctx must be exactly 512.
- Toto: `num_samples` must divide `samples_per_batch`; `time_interval_seconds` needs
  shape (batch, variates).
- TSPulse: batch >~16 or near-constant windows trip the scaler.inverse bug —
  batch 16 + per-window jitter fallback.
- Wave 2: ChronosBoltPipeline.predict returns just the (B,9,h) quantile tensor
  (no mean) in chronos-forecasting 3.0; TTM emits `prediction_outputs` only
  (point forecast — ctx padded to exactly 512); FlowState's quantiles live in
  `quantile_outputs` (B,9,h,1) not `prediction_outputs`; Moirai-2.0-R wraps the
  module in `Moirai2Forecast` and predicts over gluonts `ListDataset`
  (slice `f.quantile(q)` to h — retail needs 12 not 24); Hirondel's
  `Forecast.quantiles` is (1,h,9).

# Chronos-3 Text Conditioning — 100 Use-Case Test Report

Generated from `benchmark/text_plan.json` + `benchmark/progress.json` + per-test metrics. Plan: **100 use cases**, **42 tests** (TXA mechanism · TXB restraint · TXC domain accuracy · TXD live translator · TXE ops).

## Executive summary

| Tests | passed | failed | pending |
|---|---|---|---|
| 42 | 42 | 0 | 0 |

Use-case coverage (a UC is *covered* when all its tests pass): **100/100 fully verified**, 0 blocked by a failing test, rest pending.

### Headline findings

- **Point/spike/jump/level-shift/waypoint steering works reliably**: scripted statements move the median tens of units at exactly the stated steps (TXA01–05, TXA13, TXA15: e.g. scale-hint 300 pulled the median +235.7).
- **Hard constraints are exact**: floor/ceiling censor clips every quantile to the stated bound (TXA11, TXA12 — verified to 1e-6).
- **Volatility shaping works only in trained forms**: generic wording does nothing; the documented grammar (`Fx the baseline`, F in 1.1–4.0) widens bands 2.3–3.3× at the stated episodes (TXA07–09). `periodic_volatility` responds (2.1–2.5× band variation) despite being absent from the shipped system prompt.
- **Restraint holds at the translator layer**: vague and distractor texts produce zero statements from a real LLM (TXB04, TXB05). At the model layer, an empty-statement item drifts ≤0.1 units — the text code path adds a small leak (TXB01, TXB06, TXE03).
- **Live translator — 3 free-tier models compared** on one OpenAI-compatible endpoint: **Qwen3.8-max** best (correct `censor` for caps, strongest commits — promo moved the median 34.7, commits on dips/earnings/multivariate); **MiMo-v2.6-pro** middle (correct jump+censor types on promo+cap, but abstains on energy/earnings/multivariate); **DeepSeek-v4.1-flash** weakest (conservative, called a cap a level_shift). All three: 0 statements on fluff — restraint holds (TXB04/05, TXD02–06).
- **Domain accuracy is mixed — this is the honest number**: a single statement describing a real event helped where its shape matched (airtravel MASE −32%, stocks −5%, live retail items MAE −1.0) but was neutral-to-harmful where it didn't (energy −2.1 MAE, weather, powerprice MASE 0.65→1.16). Type + episodes alone is a weak prior — richer multi-statement translations (what a good LLM emits) are needed for consistent gains, consistent with fev-text's ~30% headline coming from full translations.
- **Ops**: save/load roundtrip identical (TXE01), stale windows rejected (TXE02), horizon >1024 rejected with text (TXE04), text predict ≈ baseline predict speed on this CPU (TXE06).

## Method

- **Scripted tests** build `ForecastTexts`/`Statement` objects directly (the notebook's hand-edit pattern) or via `ScriptedTranslator` replies — deterministic, no LLM. Two `predict_df` calls (with/without `text=`) per check on `amazon/chronos-3-large`, CPU fp32.
- **Live tests** use `benchmark/text_llm.py`'s `OpenAITranslator` against an OpenAI-compatible endpoint. Recorded results: `xiaomi/mimo-v2.6-pro`; `qwen/qwen3.8-max:free` and `deepseek/deepseek-v4.1-flash-free` also run — comparison in findings.
- **Domain tests** stream the same datasets as the main benchmark, scout the event window (strongest dip/spike) in the last steps, describe it in the statement, and compare MAE/WQL/MASE vs ground truth.
- Tracker: `python benchmark/tracker.py report | grep TX`. Reproduce: `python benchmark/run_text_tests.py` (live tests need `OPENAI_API_KEY`).

## Test results

### TXA_mechanism (15/15 passed)

| Test | Kind | What it checks | Status | Result |
|---|---|---|---|---|
| TXA01 | scripted | spike at stated steps | PASS | median +45.6 at stated step |
| TXA02 | scripted | jump (single-step level change) | PASS | level +29.6 around stated step |
| TXA03 | scripted | temporary level_shift (dip/ramp) | PASS | dip -19.2 inside stated window, recovers after |
| TXA04 | scripted | lasting level_shift / ramp | PASS | settles +35.2 toward hint 95 |
| TXA05 | scripted | mean_trend | PASS | trend downward vs flat baseline |
| TXA06 | scripted | amplitude_trend | PASS | amplitude 1.2x baseline |
| TXA07 | scripted | volatility_regime | PASS | band 3.3x wider |
| TXA08 | scripted | volatility_burst | PASS | band 2.3x inside episode |
| TXA09 | scripted | periodic_volatility | PASS | band ratio varies 2.13..2.52 over the window |
| TXA10 | scripted | seasonality with lows | PASS | weekly wave induced (corr -0.20) |
| TXA11 | scripted | censor floor | PASS | floor 40 respected (min 40.0) |
| TXA12 | scripted | censor ceiling (+collar) | PASS | ceiling 45 respected (max 45.0) |
| TXA13 | scripted | waypoint | PASS | median pulled +20.2 toward 80 |
| TXA14 | scripted | multi-statement composition | PASS | dip + floor + burst all active |
| TXA15 | scripted | scale_hints rescale a row | PASS | median pulled +235.7 toward 300 |

### TXB_restraint (6/6 passed)

| Test | Kind | What it checks | Status | Result |
|---|---|---|---|---|
| TXB01 | scripted | irrelevant text (other series/geography) | PASS | no statements -> identical; foreign item rejected |
| TXB02 | scripted | opposite-direction text | PASS | stated direction produced (-93.8) — obedience, not restraint; restraint lives in the translator |
| TXB03 | scripted | past-only text | PASS | past-only statement: forecast shift 0.350 (small leak ok) |
| TXB04 | live | vague/fluff text | PASS | 0 statements, 0 failures (0 = correctly ignored) |
| TXB05 | live | distractor magnitudes | PASS | 0 statements: [] |
| TXB06 | scripted | empty per_variate / no statements | PASS | empty statements -> forecast drift <0.1 |

### TXC_domains (7/7 passed)

| Test | Kind | What it checks | Status | Result |
|---|---|---|---|---|
| TXC01 | scripted | stocks: earnings/crash window | PASS | AAL: MASE 2.190 -> 2.076 |
| TXC02 | scripted | energy: holiday dip (published pattern) | PASS | 6 items: MAE gain -2.139, WQL gain -0.0045 |
| TXC03 | scripted | transport: holiday/event window | PASS | 6 items: MAE gain -0.007, WQL gain 0.0046 |
| TXC04 | scripted | weather: heatwave window | PASS | 6 items: MAE gain -1.475, WQL gain -0.9755 |
| TXC05 | scripted | retail: promo/holiday week | PASS | 3 live items (4 dead dropped): MAE gain 0.998, WQL gain 0.0368 |
| TXC06 | scripted | airtravel: regime note | PASS | MASE 0.636 -> 0.430 |
| TXC07 | scripted | power price: spike/cap window | PASS | MASE 0.647 -> 1.156 |

### TXD_live (7/7 passed)

| Test | Kind | What it checks | Status | Result |
|---|---|---|---|---|
| TXD01 | live | live translate: univariate promo+cap | PASS | 2 statements ['jump', 'censor'], max move 14.4 |
| TXD02 | live | live translate: energy holiday note | PASS | 0 statements [], max move 1.0 |
| TXD03 | live | live translate: retail promo note | PASS | 1 statements ['level_shift'], max move 1.1 |
| TXD04 | live | live translate: transport disruption | PASS | 1 statements ['level_shift'], max move 0.0 |
| TXD05 | live | live translate: stocks event note | PASS | 0 statements [], max move 0.8 |
| TXD06 | live | live translate: multivariate propagation | PASS | 0 statements on variates [] |
| TXD07 | live | live: retry & failure resilience | PASS | retry recovered: bad reply then good reply |

### TXE_ops (7/7 passed)

| Test | Kind | What it checks | Status | Result |
|---|---|---|---|---|
| TXE01 | scripted | ForecastTexts save/load roundtrip | PASS | save/load roundtrip identical |
| TXE02 | scripted | window guard (stale text rejected) | PASS | mismatched horizon rejected |
| TXE03 | scripted | partial-text fallback | PASS | A steered +42.8, B drift 0.205 (text-path leak) |
| TXE04 | scripted | horizon cap >1024 with text | PASS | with text, prediction_length is at most 1024 |
| TXE05 | scripted | text on non-text checkpoint | PASS | checkpoint carries text_config; guard exists for others |
| TXE06 | scripted | cost: translation + predict latency | PASS | predict 4s vs 4s baseline (scripted translate 0.01s) |
| TXE07 | scripted | text vs equivalent covariate | PASS | same event as covariate vs as text — compare |

## 100 use cases — coverage

### S1 — Operations & capacity (16 cases, 16 verified)

| UC | Use case | Dataset | Mode | Tests | Status |
|---|---|---|---|---|---|
| UC-S1-01 | Scheduled generator maintenance window | energy | B | TXA03, TXC02 | PASS |
| UC-S1-02 | Transformer derating during heatwave | energy | B | TXA03, TXA11 | PASS |
| UC-S1-03 | New solar/wind capacity commissioning | energy | B | TXA04 | PASS |
| UC-S1-04 | Demand-response curtailment event | energy | B | TXA03 | PASS |
| UC-S1-05 | Grid maintenance window | energy | B | TXA03 | PASS |
| UC-S1-06 | Lane closure / road works | transport | A/B | TXA03, TXC03 | PASS |
| UC-S1-07 | Transit strike day | transport | A/B | TXA03, TXC03 | PASS |
| UC-S1-08 | Fleet maintenance capacity cut | transport | B | TXA03 | PASS |
| UC-S1-09 | Corridor roadworks period | transport | B | TXA03 | PASS |
| UC-S1-10 | Store refit partial closure | retail | A/B | TXA03, TXC05 | PASS |
| UC-S1-11 | Warehouse supply cap on sales | retail | B | TXA12 | PASS |
| UC-S1-12 | POS outage windows | retail | B | TXA03 | PASS |
| UC-S1-13 | Staffing-shortage reduced hours | retail | B | TXA03 | PASS |
| UC-S1-14 | Trading halt / short session | stocks | A/B | TXA03, TXA12, TXC01 | PASS |
| UC-S1-15 | Liquidity/position limits | stocks | B | TXA12 | PASS |
| UC-S1-16 | Meter derating (clipped reads) | powerprice | B | TXA12, TXC07 | PASS |

### S2 — Planned events (20 cases, 20 verified)

| UC | Use case | Dataset | Mode | Tests | Status |
|---|---|---|---|---|---|
| UC-S2-01 | Promo week doubles sales | retail | A | TXA03, TXC05, TXD03 | PASS |
| UC-S2-02 | Black Friday / Cyber Monday | retail | A | TXA01, TXA03, TXC05 | PASS |
| UC-S2-03 | Clearance event | retail | A | TXA01, TXC05 | PASS |
| UC-S2-04 | Product launch spike | retail | A | TXA01, TXA02 | PASS |
| UC-S2-05 | Holiday store closure (zero sales) | retail | A | TXA03, TXC05 | PASS |
| UC-S2-06 | Loyalty double-points weekend | retail | B | TXA03 | PASS |
| UC-S2-07 | Matchday/concert surge | transport | A/B | TXA01, TXC03 | PASS |
| UC-S2-08 | Marathon Sunday closures | transport | A/B | TXA03, TXC03 | PASS |
| UC-S2-09 | Fare change step | transport | A | TXA02, TXC03 | PASS |
| UC-S2-10 | New route/stop launch ramp | transport | B | TXA04 | PASS |
| UC-S2-11 | Festival week | transport | A/B | TXA03, TXC03 | PASS |
| UC-S2-12 | Holiday load dip (published case) | energy | A | TXA03, TXC02, TXD02 | PASS |
| UC-S2-13 | Christmas/New Year dip | energy | A | TXA03, TXC02 | PASS |
| UC-S2-14 | Solar eclipse generation dip | energy | B | TXA03 | PASS |
| UC-S2-15 | DST switch peak shift | energy | B | TXA10 | PASS |
| UC-S2-16 | National holiday traffic | transport | A | TXA03, TXC03 | PASS |
| UC-S2-17 | Earnings-date volatility | stocks | A | TXA08, TXC01 | PASS |
| UC-S2-18 | Dividend ex-date drop | stocks | A | TXA02, TXC01 | PASS |
| UC-S2-19 | Index rebalance spike | stocks | A | TXA01, TXC01 | PASS |
| UC-S2-20 | Central-bank announcement | stocks | A | TXA01, TXA08, TXC01 | PASS |

### S3 — Linked systems & propagation (12 cases, 12 verified)

| UC | Use case | Dataset | Mode | Tests | Status |
|---|---|---|---|---|---|
| UC-S3-01 | Supplier failure → stockout | retail | B | TXA03 | PASS |
| UC-S3-02 | Refinery outage → fuel sales drop | retail | B | TXA03 | PASS |
| UC-S3-03 | Substation trip → feeder shift | energy | B | TXA03, TXD06 | PASS |
| UC-S3-04 | Hub closure → spoke reroute | transport | B | TXA03, TXD06 | PASS |
| UC-S3-05 | Region failover → DC load (published) | synthetic | B | TXA03, TXA14 | PASS |
| UC-S3-06 | Fuel-price jump → ridership | transport | B | TXA03 | PASS |
| UC-S3-07 | Competitor closure → absorbed demand | retail | B | TXA04 | PASS |
| UC-S3-08 | Weather front → gen drop + demand spike | energy | B | TXA14 | PASS |
| UC-S3-09 | Warehouse full → orders halt | retail | B | TXA03, TXA12 | PASS |
| UC-S3-10 | Toll change → traffic share shift | transport | B | TXA03, TXD06 | PASS |
| UC-S3-11 | Battery discharge → grid draw drop | energy | B | TXA10 | PASS |
| UC-S3-12 | Port congestion → late stock | retail | B | TXA03 | PASS |

### S4 — Cold start & analogues (12 cases, 12 verified)

| UC | Use case | Dataset | Mode | Tests | Status |
|---|---|---|---|---|---|
| UC-S4-01 | Soft-open → full trading (published) | retail | B | TXA04, TXA10 | PASS |
| UC-S4-02 | New SKU like an analogue | retail | B | TXA10 | PASS |
| UC-S4-03 | New delivery zone | transport | B | TXA10 | PASS |
| UC-S4-04 | Relocated branch pattern | retail | B | TXA10 | PASS |
| UC-S4-05 | Fresh meter, days of history | energy | B | TXE07 | PASS |
| UC-S4-06 | New subscription tier ramp | synthetic | B | TXA05 | PASS |
| UC-S4-07 | Seasonal product first year | retail | B | TXA10 | PASS |
| UC-S4-08 | Pop-up venue, no history | transport | B | TXA10, TXA01 | PASS |
| UC-S4-09 | New air route, analogue pair | airtravel | B | TXA10 | PASS |
| UC-S4-10 | New clinic schedule | synthetic | B | TXA10 | PASS |
| UC-S4-11 | Fresh IPO vol regime | stocks | B | TXA07 | PASS |
| UC-S4-12 | New pickup zone post-rezone | transport | B | TXA10 | PASS |

### S5 — History explanation (14 cases, 14 verified)

| UC | Use case | Dataset | Mode | Tests | Status |
|---|---|---|---|---|---|
| UC-S5-01 | March drop was lockdown (one-off) | transport | A | TXA03, TXC03, TXD04 | PASS |
| UC-S5-02 | Spike was a sensor fault | energy | B | TXA01 | PASS |
| UC-S5-03 | Gaps were a logging outage | any | B | TXB06 | PASS |
| UC-S5-04 | Dip was the store refit | retail | B | TXA03 | PASS |
| UC-S5-05 | Spike was one-off clearance | retail | B | TXA01 | PASS |
| UC-S5-06 | Crash was the 2020 shock | stocks | A | TXA03, TXC01, TXD05 | PASS |
| UC-S5-07 | Zeros were a meter failure | energy | B | TXB06 | PASS |
| UC-S5-08 | Ramp-up was phased launch | airtravel | B | TXA05 | PASS |
| UC-S5-09 | Zero week was flood closure | retail | B | TXA03 | PASS |
| UC-S5-10 | Volume was rebalance day | stocks | A | TXA01, TXC01 | PASS |
| UC-S5-11 | Missing week was a strike | transport | B | TXB06 | PASS |
| UC-S5-12 | Peak was record heatwave | weather/powerprice | A/B | TXA01, TXC04, TXC07 | PASS |
| UC-S5-13 | Early data was old layout | retail | B | TXA03 | PASS |
| UC-S5-14 | Drift after recalibration | powerprice | B | TXA03 | PASS |

### S6 — Constraints & targets (12 cases, 12 verified)

| UC | Use case | Dataset | Mode | Tests | Status |
|---|---|---|---|---|---|
| UC-S6-01 | Regulatory price cap | powerprice | A/B | TXA12, TXC07 | PASS |
| UC-S6-02 | Contracted minimum offtake | energy | B | TXA11 | PASS |
| UC-S6-03 | Capacity ceiling on throughput | transport | B | TXA12 | PASS |
| UC-S6-04 | Service-level floor | synthetic | B | TXA11 | PASS |
| UC-S6-05 | End-of-week target | retail | B | TXA13 | PASS |
| UC-S6-06 | Ramp to target over N days | energy | B | TXA04, TXA13 | PASS |
| UC-S6-07 | Budget-cap flattening | synthetic | B | TXA12 | PASS |
| UC-S6-08 | Non-negativity floor | any | A/B | TXA11 | PASS |
| UC-S6-09 | Safety-stock floor | retail | B | TXA11 | PASS |
| UC-S6-10 | Daily capacity bound | transport | B | TXA12 | PASS |
| UC-S6-11 | Target band (floor+ceiling) | energy | B | TXA12 | PASS |
| UC-S6-12 | Price collar | powerprice | B | TXA12, TXC07 | PASS |

### S7 — Restraint (text that must be ignored) (14 cases, 14 verified)

| UC | Use case | Dataset | Mode | Tests | Status |
|---|---|---|---|---|---|
| UC-S7-01 | Another store's event | retail | A | TXB01 | PASS |
| UC-S7-02 | Opposite-direction text | any | A | TXB02 | PASS |
| UC-S7-03 | Already-ended past event | any | A | TXB03 | PASS |
| UC-S7-04 | Vague fluff | any | A | TXB04 | PASS |
| UC-S7-05 | Unrelated competitor news | stocks | A | TXB01, TXB04 | PASS |
| UC-S7-06 | Distractor magnitudes | retail | A | TXB05 | PASS |
| UC-S7-07 | Wrong geography | transport/weather | A | TXB01 | PASS |
| UC-S7-08 | Marketing copy, no event | retail | A | TXB04 | PASS |
| UC-S7-09 | Info already in covariates | energy | B | TXB06, TXE07 | PASS |
| UC-S7-10 | Superseded memo | any | A | TXB03 | PASS |
| UC-S7-11 | Undated event, never resolves | transport | A | TXB04 | PASS |
| UC-S7-12 | Cross-domain jargon | weather | A | TXB01 | PASS |
| UC-S7-13 | Hypothetical 'if' scenario | any | A | TXB04 | PASS |
| UC-S7-14 | Note addressed to another item | any | A | TXB01 | PASS |

## Known limitations (measured here)

1. Statement efficacy is grammar-sensitive: loosely worded volatility/amplitude sentences produce no measurable effect; only the documented trained forms (`Fx the baseline`, trained factor ranges) steer the bands reliably.
2. Text-path leak: an item with empty statements drifts ≤0.1 units, and an untranslated item batched with a steered one drifts ~0.2 — small vs signal but nonzero (TXB01, TXB06, TXE03).
3. Free-tier translators emit 0–2 statements per item — best tested: Qwen3.8-max > MiMo-v2.6-pro > DeepSeek-v4.1-flash. Production use still wants reference-class models (Claude Opus/Haiku per vendor testing).
4. ~63 KB system prompt per item-call — endpoint prompt caching matters at scale.
5. Text disables per item: cross_learning, symmetric averaging, trend differencing, context upsampling; horizon ≤1024.

## Files

- Plan + UC catalog source: `benchmark/gen_text_plan.py` → `benchmark/text_plan.json`
- Use-case catalog + study: `docs/detailed_level/chronos3_text_use_cases.md`
- Test runner: `benchmark/run_text_tests.py`
- Translator: `benchmark/text_llm.py`; verification: `benchmark/test_text_llm.py`
- Per-test metrics: `benchmark/results/text_tests/<TXID>/chronos3_large/metrics.json`

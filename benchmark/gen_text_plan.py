"""Generate benchmark/text_plan.json and register its tests in progress.json.

Chronos-3 text-conditioning test program: 100 use cases (UC-S1..S7-*) mapped
onto this repo's datasets, grouped into executable tests (TXA mechanism,
TXB restraint, TXC domain accuracy, TXD live-LLM, TXE ops).

Run:  .venv/bin/python benchmark/gen_text_plan.py
Then: .venv/bin/python benchmark/tracker.py report | grep TX
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PLAN = ROOT / "text_plan.json"

# ------------------------------------------------------------------ families
FAMILIES = {
    "S1": "Operations & capacity",
    "S2": "Planned events",
    "S3": "Linked systems & propagation",
    "S4": "Cold start & analogues",
    "S5": "History explanation",
    "S6": "Constraints & targets",
    "S7": "Restraint (text that must be ignored)",
}

# ------------------------------------------------------------------ use cases
# (uc_id, title, datasets, mode, covering tests) — titles mirror the study doc
UCS: list[tuple[str, str, str, str, list[str]]] = [
    # S1 — operations & capacity ------------------------------------------------
    ("UC-S1-01", "Scheduled generator maintenance window", "energy", "B", ["TXA03", "TXC02"]),
    ("UC-S1-02", "Transformer derating during heatwave", "energy", "B", ["TXA03", "TXA11"]),
    ("UC-S1-03", "New solar/wind capacity commissioning", "energy", "B", ["TXA04"]),
    ("UC-S1-04", "Demand-response curtailment event", "energy", "B", ["TXA03"]),
    ("UC-S1-05", "Grid maintenance window", "energy", "B", ["TXA03"]),
    ("UC-S1-06", "Lane closure / road works", "transport", "A/B", ["TXA03", "TXC03"]),
    ("UC-S1-07", "Transit strike day", "transport", "A/B", ["TXA03", "TXC03"]),
    ("UC-S1-08", "Fleet maintenance capacity cut", "transport", "B", ["TXA03"]),
    ("UC-S1-09", "Corridor roadworks period", "transport", "B", ["TXA03"]),
    ("UC-S1-10", "Store refit partial closure", "retail", "A/B", ["TXA03", "TXC05"]),
    ("UC-S1-11", "Warehouse supply cap on sales", "retail", "B", ["TXA12"]),
    ("UC-S1-12", "POS outage windows", "retail", "B", ["TXA03"]),
    ("UC-S1-13", "Staffing-shortage reduced hours", "retail", "B", ["TXA03"]),
    ("UC-S1-14", "Trading halt / short session", "stocks", "A/B", ["TXA03", "TXA12", "TXC01"]),
    ("UC-S1-15", "Liquidity/position limits", "stocks", "B", ["TXA12"]),
    ("UC-S1-16", "Meter derating (clipped reads)", "powerprice", "B", ["TXA12", "TXC07"]),
    # S2 — planned events ---------------------------------------------------------
    ("UC-S2-01", "Promo week doubles sales", "retail", "A", ["TXA03", "TXC05", "TXD03"]),
    ("UC-S2-02", "Black Friday / Cyber Monday", "retail", "A", ["TXA01", "TXA03", "TXC05"]),
    ("UC-S2-03", "Clearance event", "retail", "A", ["TXA01", "TXC05"]),
    ("UC-S2-04", "Product launch spike", "retail", "A", ["TXA01", "TXA02"]),
    ("UC-S2-05", "Holiday store closure (zero sales)", "retail", "A", ["TXA03", "TXC05"]),
    ("UC-S2-06", "Loyalty double-points weekend", "retail", "B", ["TXA03"]),
    ("UC-S2-07", "Matchday/concert surge", "transport", "A/B", ["TXA01", "TXC03"]),
    ("UC-S2-08", "Marathon Sunday closures", "transport", "A/B", ["TXA03", "TXC03"]),
    ("UC-S2-09", "Fare change step", "transport", "A", ["TXA02", "TXC03"]),
    ("UC-S2-10", "New route/stop launch ramp", "transport", "B", ["TXA04"]),
    ("UC-S2-11", "Festival week", "transport", "A/B", ["TXA03", "TXC03"]),
    ("UC-S2-12", "Holiday load dip (published case)", "energy", "A", ["TXA03", "TXC02", "TXD02"]),
    ("UC-S2-13", "Christmas/New Year dip", "energy", "A", ["TXA03", "TXC02"]),
    ("UC-S2-14", "Solar eclipse generation dip", "energy", "B", ["TXA03"]),
    ("UC-S2-15", "DST switch peak shift", "energy", "B", ["TXA10"]),
    ("UC-S2-16", "National holiday traffic", "transport", "A", ["TXA03", "TXC03"]),
    ("UC-S2-17", "Earnings-date volatility", "stocks", "A", ["TXA08", "TXC01"]),
    ("UC-S2-18", "Dividend ex-date drop", "stocks", "A", ["TXA02", "TXC01"]),
    ("UC-S2-19", "Index rebalance spike", "stocks", "A", ["TXA01", "TXC01"]),
    ("UC-S2-20", "Central-bank announcement", "stocks", "A", ["TXA01", "TXA08", "TXC01"]),
    # S3 — linked systems & propagation ------------------------------------------
    ("UC-S3-01", "Supplier failure → stockout", "retail", "B", ["TXA03"]),
    ("UC-S3-02", "Refinery outage → fuel sales drop", "retail", "B", ["TXA03"]),
    ("UC-S3-03", "Substation trip → feeder shift", "energy", "B", ["TXA03", "TXD06"]),
    ("UC-S3-04", "Hub closure → spoke reroute", "transport", "B", ["TXA03", "TXD06"]),
    ("UC-S3-05", "Region failover → DC load (published)", "synthetic", "B", ["TXA03", "TXA14"]),
    ("UC-S3-06", "Fuel-price jump → ridership", "transport", "B", ["TXA03"]),
    ("UC-S3-07", "Competitor closure → absorbed demand", "retail", "B", ["TXA04"]),
    ("UC-S3-08", "Weather front → gen drop + demand spike", "energy", "B", ["TXA14"]),
    ("UC-S3-09", "Warehouse full → orders halt", "retail", "B", ["TXA03", "TXA12"]),
    ("UC-S3-10", "Toll change → traffic share shift", "transport", "B", ["TXA03", "TXD06"]),
    ("UC-S3-11", "Battery discharge → grid draw drop", "energy", "B", ["TXA10"]),
    ("UC-S3-12", "Port congestion → late stock", "retail", "B", ["TXA03"]),
    # S4 — cold start & analogues -------------------------------------------------
    ("UC-S4-01", "Soft-open → full trading (published)", "retail", "B", ["TXA04", "TXA10"]),
    ("UC-S4-02", "New SKU like an analogue", "retail", "B", ["TXA10"]),
    ("UC-S4-03", "New delivery zone", "transport", "B", ["TXA10"]),
    ("UC-S4-04", "Relocated branch pattern", "retail", "B", ["TXA10"]),
    ("UC-S4-05", "Fresh meter, days of history", "energy", "B", ["TXE07"]),
    ("UC-S4-06", "New subscription tier ramp", "synthetic", "B", ["TXA05"]),
    ("UC-S4-07", "Seasonal product first year", "retail", "B", ["TXA10"]),
    ("UC-S4-08", "Pop-up venue, no history", "transport", "B", ["TXA10", "TXA01"]),
    ("UC-S4-09", "New air route, analogue pair", "airtravel", "B", ["TXA10"]),
    ("UC-S4-10", "New clinic schedule", "synthetic", "B", ["TXA10"]),
    ("UC-S4-11", "Fresh IPO vol regime", "stocks", "B", ["TXA07"]),
    ("UC-S4-12", "New pickup zone post-rezone", "transport", "B", ["TXA10"]),
    # S5 — history explanation ----------------------------------------------------
    ("UC-S5-01", "March drop was lockdown (one-off)", "transport", "A", ["TXA03", "TXC03", "TXD04"]),
    ("UC-S5-02", "Spike was a sensor fault", "energy", "B", ["TXA01"]),
    ("UC-S5-03", "Gaps were a logging outage", "any", "B", ["TXB06"]),
    ("UC-S5-04", "Dip was the store refit", "retail", "B", ["TXA03"]),
    ("UC-S5-05", "Spike was one-off clearance", "retail", "B", ["TXA01"]),
    ("UC-S5-06", "Crash was the 2020 shock", "stocks", "A", ["TXA03", "TXC01", "TXD05"]),
    ("UC-S5-07", "Zeros were a meter failure", "energy", "B", ["TXB06"]),
    ("UC-S5-08", "Ramp-up was phased launch", "airtravel", "B", ["TXA05"]),
    ("UC-S5-09", "Zero week was flood closure", "retail", "B", ["TXA03"]),
    ("UC-S5-10", "Volume was rebalance day", "stocks", "A", ["TXA01", "TXC01"]),
    ("UC-S5-11", "Missing week was a strike", "transport", "B", ["TXB06"]),
    ("UC-S5-12", "Peak was record heatwave", "weather/powerprice", "A/B", ["TXA01", "TXC04", "TXC07"]),
    ("UC-S5-13", "Early data was old layout", "retail", "B", ["TXA03"]),
    ("UC-S5-14", "Drift after recalibration", "powerprice", "B", ["TXA03"]),
    # S6 — constraints & targets --------------------------------------------------
    ("UC-S6-01", "Regulatory price cap", "powerprice", "A/B", ["TXA12", "TXC07"]),
    ("UC-S6-02", "Contracted minimum offtake", "energy", "B", ["TXA11"]),
    ("UC-S6-03", "Capacity ceiling on throughput", "transport", "B", ["TXA12"]),
    ("UC-S6-04", "Service-level floor", "synthetic", "B", ["TXA11"]),
    ("UC-S6-05", "End-of-week target", "retail", "B", ["TXA13"]),
    ("UC-S6-06", "Ramp to target over N days", "energy", "B", ["TXA04", "TXA13"]),
    ("UC-S6-07", "Budget-cap flattening", "synthetic", "B", ["TXA12"]),
    ("UC-S6-08", "Non-negativity floor", "any", "A/B", ["TXA11"]),
    ("UC-S6-09", "Safety-stock floor", "retail", "B", ["TXA11"]),
    ("UC-S6-10", "Daily capacity bound", "transport", "B", ["TXA12"]),
    ("UC-S6-11", "Target band (floor+ceiling)", "energy", "B", ["TXA12"]),
    ("UC-S6-12", "Price collar", "powerprice", "B", ["TXA12", "TXC07"]),
    # S7 — restraint --------------------------------------------------------------
    ("UC-S7-01", "Another store's event", "retail", "A", ["TXB01"]),
    ("UC-S7-02", "Opposite-direction text", "any", "A", ["TXB02"]),
    ("UC-S7-03", "Already-ended past event", "any", "A", ["TXB03"]),
    ("UC-S7-04", "Vague fluff", "any", "A", ["TXB04"]),
    ("UC-S7-05", "Unrelated competitor news", "stocks", "A", ["TXB01", "TXB04"]),
    ("UC-S7-06", "Distractor magnitudes", "retail", "A", ["TXB05"]),
    ("UC-S7-07", "Wrong geography", "transport/weather", "A", ["TXB01"]),
    ("UC-S7-08", "Marketing copy, no event", "retail", "A", ["TXB04"]),
    ("UC-S7-09", "Info already in covariates", "energy", "B", ["TXB06", "TXE07"]),
    ("UC-S7-10", "Superseded memo", "any", "A", ["TXB03"]),
    ("UC-S7-11", "Undated event, never resolves", "transport", "A", ["TXB04"]),
    ("UC-S7-12", "Cross-domain jargon", "weather", "A", ["TXB01"]),
    ("UC-S7-13", "Hypothetical 'if' scenario", "any", "A", ["TXB04"]),
    ("UC-S7-14", "Note addressed to another item", "any", "A", ["TXB01"]),
]

# ------------------------------------------------------------------ tests
# kind: scripted (deterministic, no LLM) | live (needs OPENAI_API_KEY) | ops
TESTS: list[dict] = [
    # ---- TXA: mechanism coverage — one per statement type, on synthetic data
    {"id": "TXA01", "phase": "TXA_mechanism", "kind": "scripted", "title": "spike at stated steps",
     "method": "ScriptedTranslator reply with a spike statement (episodes in window) on a smooth synthetic series; predict_df(text).",
     "verify": "median at stated steps exceeds baseline by the stated share of context range; off-episode steps ~unchanged"},
    {"id": "TXA02", "phase": "TXA_mechanism", "kind": "scripted", "title": "jump (single-step level change)",
     "method": "jump statement 1 step into the window.", "verify": "level steps at the stated step, persists if lasting"},
    {"id": "TXA03", "phase": "TXA_mechanism", "kind": "scripted", "title": "temporary level_shift (dip/ramp)",
     "method": "temporary level_shift spanning steps a..b with 'about q of the context range' height.",
     "verify": "median drops inside (a,b), returns near baseline after b; hint rescales magnitude"},
    {"id": "TXA04", "phase": "TXA_mechanism", "kind": "scripted", "title": "lasting level_shift / ramp",
     "method": "lasting level_shift from step 0, settling 'over 36 steps' (ramp form).",
     "verify": "median moves monotonically toward the new level across the stated run-in"},
    {"id": "TXA05", "phase": "TXA_mechanism", "kind": "scripted", "title": "mean_trend",
     "method": "mean_trend statement ending 'by J steps into the forecast window'.",
     "verify": "median slope changes sign/magnitude as stated"},
    {"id": "TXA06", "phase": "TXA_mechanism", "kind": "scripted", "title": "amplitude_trend",
     "method": "amplitude_trend on a seasonal synthetic series.", "verify": "seasonal amplitude grows/shrinks as stated"},
    {"id": "TXA07", "phase": "TXA_mechanism", "kind": "scripted", "title": "volatility_regime",
     "method": "lasting volatility_regime statement.", "verify": "quantile band width changes vs baseline, median ~unchanged"},
    {"id": "TXA08", "phase": "TXA_mechanism", "kind": "scripted", "title": "volatility_burst",
     "method": "volatility_burst over a stated episode.", "verify": "band widens inside the episode only"},
    {"id": "TXA09", "phase": "TXA_mechanism", "kind": "scripted", "title": "periodic_volatility",
     "method": "periodic_volatility with period + marks.", "verify": "band width alternates on the stated period"},
    {"id": "TXA10", "phase": "TXA_mechanism", "kind": "scripted", "title": "seasonality with lows",
     "method": "seasonality period_steps=7, trough marks; synthetic series with weak/no weekly cycle.",
     "verify": "forecast develops the stated weekly cycle with lows on the marked steps"},
    {"id": "TXA11", "phase": "TXA_mechanism", "kind": "scripted", "title": "censor floor",
     "method": "floor=40 on a series whose baseline forecast dips below.", "verify": "all quantiles >= 40 where it holds"},
    {"id": "TXA12", "phase": "TXA_mechanism", "kind": "scripted", "title": "censor ceiling (+collar)",
     "method": "ceiling=45; then both floor+ceiling band.", "verify": "all quantiles <= 45 / inside band where it holds"},
    {"id": "TXA13", "phase": "TXA_mechanism", "kind": "scripted", "title": "waypoint",
     "method": "waypoint 'reaches about X at step k'.", "verify": "median passes near X at step k"},
    {"id": "TXA14", "phase": "TXA_mechanism", "kind": "scripted", "title": "multi-statement composition",
     "method": "level_shift + seasonality + censor in one item.", "verify": "all three effects present simultaneously"},
    {"id": "TXA15", "phase": "TXA_mechanism", "kind": "scripted", "title": "scale_hints rescale a row",
     "method": "statement whose sentence states a level far above the context range.",
     "verify": "forecast level moves toward the hinted level (ScaleHints path)"},
    # ---- TXB: restraint — correct answer is an unchanged forecast
    {"id": "TXB01", "phase": "TXB_restraint", "kind": "scripted", "title": "irrelevant text (other series/geography)",
     "method": "statement-free reply / text about another item; ForecastTexts with no statements.",
     "verify": "text forecast == baseline within tolerance"},
    {"id": "TXB02", "phase": "TXB_restraint", "kind": "scripted", "title": "opposite-direction text",
     "method": "live or scripted 'demand falls' on a rising series.",
     "verify": "either no statements survive, or the stated effect is produced (never an unverifiable drift)"},
    {"id": "TXB03", "phase": "TXB_restraint", "kind": "scripted", "title": "past-only text",
     "method": "statement anchored entirely before the window.", "verify": "forecast unaffected beyond stated eps"},
    {"id": "TXB04", "phase": "TXB_restraint", "kind": "live", "title": "vague/fluff text",
     "method": "translate 'team is excited for next week' via live LLM.",
     "verify": "empty statements or failure recorded; forecast == baseline"},
    {"id": "TXB05", "phase": "TXB_restraint", "kind": "live", "title": "distractor magnitudes",
     "method": "translate 'sales may 10x someday' via live LLM.",
     "verify": "no statement lands in the window, or effect is placed/sized sanely"},
    {"id": "TXB06", "phase": "TXB_restraint", "kind": "scripted", "title": "empty per_variate / no statements",
     "method": "tool reply with empty statements.", "verify": "identical to baseline"},
    # ---- TXC: domain accuracy on real datasets (scout a real event window first)
    {"id": "TXC01", "phase": "TXC_domains", "kind": "scripted", "title": "stocks: earnings/crash window",
     "method": "pick a stock window containing a documented event (earnings vol / crash rebound); text states it; WQL+MAE vs truth and vs no-text.",
     "verify": "text forecast beats no-text on the event window or never worsens it"},
    {"id": "TXC02", "phase": "TXC_domains", "kind": "scripted", "title": "energy: holiday dip (published pattern)",
     "method": "window ending just before a public holiday in monash_electricity_hourly; note states holiday + prior-year dip size.",
     "verify": "MAE on the holiday hours improves vs no-text (target: direction matches dip)"},
    {"id": "TXC03", "phase": "TXC_domains", "kind": "scripted", "title": "transport: holiday/event window",
     "method": "uber_tlc_hourly window over a known holiday or disruption; note states it.",
     "verify": "MAE/WQL improves on the stated hours"},
    {"id": "TXC04", "phase": "TXC_domains", "kind": "scripted", "title": "weather: heatwave window",
     "method": "monash_weather window with an extreme stretch; note states the heatwave.",
     "verify": "quantiles cover the extreme better than no-text"},
    {"id": "TXC05", "phase": "TXC_domains", "kind": "scripted", "title": "retail: promo/holiday week",
     "method": "dominick window over a promo or holiday week; note states the promo lift.",
     "verify": "weekly WQL improves on the promo week"},
    {"id": "TXC06", "phase": "TXC_domains", "kind": "scripted", "title": "airtravel: regime note",
     "method": "AirPassengers cut mid-history; note explains the growth regime.",
     "verify": "level/trend placement improves vs no-text"},
    {"id": "TXC07", "phase": "TXC_domains", "kind": "scripted", "title": "power price: spike/cap window",
     "method": "electricity_price window with spikes; note states cap/spike.",
     "verify": "spike coverage and cap clipping verified vs truth"},
    # ---- TXD: live OpenAI translation quality (xkiro / OpenAI-compatible)
    {"id": "TXD01", "phase": "TXD_live", "kind": "live", "title": "live translate: univariate promo+cap",
     "method": "OpenAITranslator(deepseek-v4.1-flash via xkiro) on a retail note; inspect statements.",
     "verify": "valid statements parsed; forecast steers", "done": True},
    {"id": "TXD02", "phase": "TXD_live", "kind": "live", "title": "live translate: energy holiday note",
     "method": "holiday note over a real energy window.", "verify": "statements carry correct dates/steps"},
    {"id": "TXD03", "phase": "TXD_live", "kind": "live", "title": "live translate: retail promo note",
     "method": "promo note over dominick weekly window.", "verify": "lift placed inside promo weeks"},
    {"id": "TXD04", "phase": "TXD_live", "kind": "live", "title": "live translate: transport disruption",
     "method": "lockdown/strike note over uber window.", "verify": "episodes land on the stated dates"},
    {"id": "TXD05", "phase": "TXD_live", "kind": "live", "title": "live translate: stocks event note",
     "method": "earnings/crash note over a stock window.", "verify": "volatility/level statement placed correctly"},
    {"id": "TXD06", "phase": "TXD_live", "kind": "live", "title": "live translate: multivariate propagation",
     "method": "two-column df; note about series A driving B.", "verify": "statements routed to correct variate(s)"},
    {"id": "TXD07", "phase": "TXD_live", "kind": "live", "title": "live: retry & failure resilience",
     "method": "inject a malformed reply then a good one (responder mix).",
     "verify": "bad item retried, good item translated; failures recorded"},
    # ---- TXE: ops/engineering
    {"id": "TXE01", "phase": "TXE_ops", "kind": "scripted", "title": "ForecastTexts save/load roundtrip",
     "method": "save -> load -> predict; compare.", "verify": "identical forecast"},
    {"id": "TXE02", "phase": "TXE_ops", "kind": "scripted", "title": "window guard (stale text rejected)",
     "method": "translate then shift cutoff/horizon; predict.", "verify": "ValueError naming the mismatch"},
    {"id": "TXE03", "phase": "TXE_ops", "kind": "scripted", "title": "partial-text fallback",
     "method": "items with and without text in one df.", "verify": "text items steered; others plain"},
    {"id": "TXE04", "phase": "TXE_ops", "kind": "scripted", "title": "horizon cap >1024 with text",
     "method": "prediction_length>1024 with text.", "verify": "clear ValueError"},
    {"id": "TXE05", "phase": "TXE_ops", "kind": "scripted", "title": "text on non-text checkpoint",
     "method": "text= on a checkpoint without text_config (if available).", "verify": "clear error"},
    {"id": "TXE06", "phase": "TXE_ops", "kind": "scripted", "title": "cost: translation + predict latency",
     "method": "time translate_df (scripted) and predict_df(text) vs baseline per item.",
     "verify": "recorded; no pathological blowup"},
    {"id": "TXE07", "phase": "TXE_ops", "kind": "scripted", "title": "text vs equivalent covariate",
     "method": "same event as known-future covariate vs as text; compare forecasts.",
     "verify": "directionally similar steering; differences documented"},
]

TOTAL_UC = len(UCS)
assert TOTAL_UC == 100, TOTAL_UC


def main() -> int:
    plan = {
        "meta": {
            "name": "chronos3_text_conditioning_plan",
            "version": "1.0",
            "created": "2026-12-14",
            "branch": "timestral_vs_chronos3",
            "purpose": "100 use cases for Chronos-3 text steering (fev-text families S1-S7) mapped to repo datasets; executable tests TX* tracked in progress.json",
            "study_doc": "docs/detailed_level/chronos3_text_use_cases.md",
            "translator": "benchmark/text_llm.py (OpenAITranslator / ScriptedTranslator)",
            "verify_modes": {
                "A": "accuracy vs truth on a real event window",
                "B": "behavioral — direction/placement/magnitude of the stated effect",
            },
        },
        "families": FAMILIES,
        "use_cases": [
            {"id": u, "family": u.split("-")[1], "title": t, "datasets": ds, "mode": m, "tests": tests}
            for u, t, ds, m, tests in UCS
        ],
        "tests": TESTS,
    }
    PLAN.write_text(json.dumps(plan, indent=1) + "\n")
    print(f"wrote {PLAN}: {len(UCS)} use cases, {len(TESTS)} tests")

    # register tests in progress.json — chronos-only: timestral marked skipped
    from tracker import ProgressTracker

    tr = ProgressTracker(ROOT / "progress.json")
    for t in TESTS:
        tid = t["id"]
        if t.get("done"):
            tr._entry(tid, "chronos3_large").update(
                status="passed", notes="verified live via xkiro/deepseek (text_llm session)")
        else:
            tr._entry(tid, "chronos3_large").setdefault("status", "pending")
        tr._entry(tid, "timestral_209m").update(
            status="skipped", error="chronos-3-only feature (text conditioning)")
    tr._save()
    print(f"registered {len(TESTS)} TX tests in progress.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

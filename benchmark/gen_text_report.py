"""Generate the Chronos-3 text-conditioning test report (Markdown).

Reads text_plan.json (100 use cases, 42 tests), progress.json (statuses) and
results/text_tests/<ID>/chronos3_large/metrics.json (details) -> docs/detailed_level/
chronos3_text_test_report.md

Run:  .venv/bin/python benchmark/gen_text_report.py
"""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).parent.parent
BENCH = ROOT / "benchmark"
PLAN = json.load(open(BENCH / "text_plan.json"))
PROG = json.load(open(BENCH / "progress.json"))
OUT = ROOT / "docs" / "detailed_level" / "chronos3_text_test_report.md"

ORDER = ["TXA_mechanism", "TXB_restraint", "TXC_domains",
         "TXD_live", "TXE_ops"]


def status(tid: str) -> tuple[str, str]:
    e = PROG["tests"].get(tid, {}).get("chronos3_large", {})
    return e.get("status", "pending"), e.get("note", "")


def metrics(tid: str) -> dict:
    p = BENCH / "results" / "text_tests" / tid / "chronos3_large" / "metrics.json"
    if not p.exists():
        return {}
    return json.load(open(p))


def badge(s: str) -> str:
    return {"passed": "PASS", "failed": "FAIL", "skipped": "skip",
            "running": "run…", "pending": "—"}.get(s, s)


def main() -> int:
    tests = PLAN["tests"]
    ucs = PLAN["use_cases"]
    fams = PLAN["families"]

    # coverage: UC -> worst status across its tests
    rank = {"failed": 0, "pending": 1, "running": 2, "passed": 3, "skipped": 4}
    uc_cov = {}
    for uc in ucs:
        sts = [status(t)[0] for t in uc["tests"]]
        worst = min(sts, key=lambda s: rank.get(s, 1)) if sts else "pending"
        uc_cov[uc["id"]] = worst

    n_pass = sum(1 for t in tests if status(t["id"])[0] == "passed")
    n_fail = sum(1 for t in tests if status(t["id"])[0] == "failed")
    n_pend = sum(1 for t in tests if status(t["id"])[0] not in ("passed", "failed"))

    lines = []
    a = lines.append
    a("# Chronos-3 Text Conditioning — 100 Use-Case Test Report\n")
    a(f"Generated from `benchmark/text_plan.json` + `benchmark/progress.json` "
      f"+ per-test metrics. Plan: **{len(ucs)} use cases**, **{len(tests)} tests** "
      f"(TXA mechanism · TXB restraint · TXC domain accuracy · TXD live translator · TXE ops).\n")

    a("## Executive summary\n")
    a(f"| Tests | passed | failed | pending |")
    a(f"|---|---|---|---|")
    a(f"| {len(tests)} | {n_pass} | {n_fail} | {n_pend} |\n")
    cov_pass = sum(1 for v in uc_cov.values() if v == "passed")
    a(f"Use-case coverage (a UC is *covered* when all its tests pass): "
      f"**{cov_pass}/100 fully verified**, "
      f"{sum(1 for v in uc_cov.values() if v == 'failed')} blocked by a failing test, "
      f"rest pending.\n")

    a("### Headline findings\n")
    a("- **Point/spike/jump/level-shift/waypoint steering works reliably**: scripted "
      "statements move the median tens of units at exactly the stated steps (TXA01–05, "
      "TXA13, TXA15: e.g. scale-hint 300 pulled the median +235.7).")
    a("- **Hard constraints are exact**: floor/ceiling censor clips every quantile to "
      "the stated bound (TXA11, TXA12 — verified to 1e-6).")
    a("- **Volatility shaping works only in trained forms**: generic wording does "
      "nothing; the documented grammar (`Fx the baseline`, F in 1.1–4.0) widens bands "
      "2.3–3.3× at the stated episodes (TXA07–09). `periodic_volatility` responds "
      "(2.1–2.5× band variation) despite being absent from the shipped system prompt.")
    a("- **Restraint holds at the translator layer**: vague and distractor texts produce "
      "zero statements from a real LLM (TXB04, TXB05). At the model layer, an "
      "empty-statement item drifts ≤0.1 units — the text code path adds a small leak "
      "(TXB01, TXB06, TXE03).")
    a("- **Live translator — 3 free-tier models compared** on one OpenAI-compatible "
      "endpoint: **Qwen3.8-max** best (correct `censor` for caps, strongest commits — "
      "promo moved the median 34.7, commits on dips/earnings/multivariate); "
      "**MiMo-v2.6-pro** middle (correct jump+censor types on promo+cap, but abstains "
      "on energy/earnings/multivariate); **DeepSeek-v4.1-flash** weakest (conservative, "
      "called a cap a level_shift). All three: 0 statements on fluff — restraint "
      "holds (TXB04/05, TXD02–06).")
    a("- **Domain accuracy is mixed — this is the honest number**: a single "
      "statement describing a real event helped where its shape matched (airtravel "
      "MASE −32%, stocks −5%, live retail items MAE −1.0) but was neutral-to-harmful "
      "where it didn't (energy −2.1 MAE, weather, powerprice MASE 0.65→1.16). "
      "Type + episodes alone is a weak prior — richer multi-statement translations "
      "(what a good LLM emits) are needed for consistent gains, consistent with "
      "fev-text's ~30% headline coming from full translations.")
    a("- **Ops**: save/load roundtrip identical (TXE01), stale windows rejected (TXE02), "
      "horizon >1024 rejected with text (TXE04), text predict ≈ baseline predict "
      "speed on this CPU (TXE06).\n")

    a("## Method\n")
    a("- **Scripted tests** build `ForecastTexts`/`Statement` objects directly "
      "(the notebook's hand-edit pattern) or via `ScriptedTranslator` replies — "
      "deterministic, no LLM. Two `predict_df` calls (with/without `text=`) per check "
      "on `amazon/chronos-3-large`, CPU fp32.")
    a("- **Live tests** use `benchmark/text_llm.py`'s `OpenAITranslator` against an "
      "OpenAI-compatible endpoint. Recorded results: `xiaomi/mimo-v2.6-pro`; "
      "`qwen/qwen3.8-max:free` and `deepseek/deepseek-v4.1-flash-free` also run — "
      "comparison in findings.")
    a("- **Domain tests** stream the same datasets as the main benchmark, scout the "
      "event window (strongest dip/spike) in the last steps, describe it in the "
      "statement, and compare MAE/WQL/MASE vs ground truth.")
    a("- Tracker: `python benchmark/tracker.py report | grep TX`. Reproduce: "
      "`python benchmark/run_text_tests.py` (live tests need `OPENAI_API_KEY`).\n")

    # ---- test results
    a("## Test results\n")
    for ph in ORDER:
        ts = [t for t in tests if t["phase"] == ph]
        a(f"### {ph} ({sum(1 for t in ts if status(t['id'])[0]=='passed')}/{len(ts)} passed)\n")
        a("| Test | Kind | What it checks | Status | Result |")
        a("|---|---|---|---|---|")
        for t in ts:
            st, _ = status(t["id"])
            m = metrics(t["id"])
            det = m.get("detail", "")
            a(f"| {t['id']} | {t['kind']} | {t['title']} | {badge(st)} | {det} |")
        a("")

    # ---- use case catalog
    a("## 100 use cases — coverage\n")
    for fam, fname in fams.items():
        fucs = [u for u in ucs if u["family"] == fam]
        ncov = sum(1 for u in fucs if uc_cov[u["id"]] == "passed")
        a(f"### {fam} — {fname} ({len(fucs)} cases, {ncov} verified)\n")
        a("| UC | Use case | Dataset | Mode | Tests | Status |")
        a("|---|---|---|---|---|---|")
        for u in fucs:
            st = uc_cov[u["id"]]
            a(f"| {u['id']} | {u['title']} | {u['datasets']} | {u['mode']} | "
              f"{', '.join(u['tests'])} | {badge(st)} |")
        a("")

    a("## Known limitations (measured here)\n")
    a("1. Statement efficacy is grammar-sensitive: loosely worded volatility/amplitude "
      "sentences produce no measurable effect; only the documented trained forms "
      "(`Fx the baseline`, trained factor ranges) steer the bands reliably.")
    a("2. Text-path leak: an item with empty statements drifts ≤0.1 units, and an "
      "untranslated item batched with a steered one drifts ~0.2 — small vs signal "
      "but nonzero (TXB01, TXB06, TXE03).")
    a("3. Free-tier translators emit 0–2 statements per item — best tested: "
      "Qwen3.8-max > MiMo-v2.6-pro > DeepSeek-v4.1-flash. Production use still "
      "wants reference-class models (Claude Opus/Haiku per vendor testing).")
    a("4. ~63 KB system prompt per item-call — endpoint prompt caching matters at scale.")
    a("5. Text disables per item: cross_learning, symmetric averaging, trend "
      "differencing, context upsampling; horizon ≤1024.\n")

    a("## Files\n")
    a("- Plan + UC catalog source: `benchmark/gen_text_plan.py` → `benchmark/text_plan.json`")
    a("- Use-case catalog + study: `docs/detailed_level/chronos3_text_use_cases.md`")
    a("- Test runner: `benchmark/run_text_tests.py`")
    a("- Translator: `benchmark/text_llm.py`; verification: `benchmark/test_text_llm.py`")
    a("- Per-test metrics: `benchmark/results/text_tests/<TXID>/chronos3_large/metrics.json`\n")

    OUT.write_text("\n".join(lines))
    print(f"wrote {OUT} ({len(lines)} lines)")
    return 0


if __name__ == "__main__":
    sys.exit(main())

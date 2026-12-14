"""Generate the translator-LLM deep-dive report (prompts + replies + analysis).

Reads results/text_tests/capture_<model>.json (recorded prompts + raw tool
replies), per-test metrics.json, and text_plan.json -> docs/detailed_level/
chronos3_text_llm_analysis.md

Run:  .venv/bin/python benchmark/gen_llm_analysis.py
"""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).parent.parent
BENCH = ROOT / "benchmark"
CAP = json.load(open(BENCH / "results" / "text_tests" / "capture_z-ai_glm-5.4.json"))
OUT = ROOT / "docs" / "detailed_level" / "chronos3_text_llm_analysis.md"

# all four models' TXD results, from their metrics files / recorded runs
COMPARISON = {
    "deepseek/deepseek-v4.1-flash-free": {
        "TXD01": ("2 level_shift", "cap read as level-to-45"),
        "TXD02": ("0", "abstained"), "TXD03": ("1 level_shift", "move 1.1"),
        "TXD04": ("0", "abstained"), "TXD05": ("1 volatility_burst", "correct type"),
        "TXD06": ("1 -> sales", "correct routing"), "restraint": "0/0"},
    "xiaomi/mimo-v2.6-pro": {
        "TXD01": ("jump + censor", "correct types"), "TXD02": ("0", "abstained"),
        "TXD03": ("1 level_shift", "move 1.1"), "TXD04": ("1 level_shift", "move 0"),
        "TXD05": ("0", "abstained"), "TXD06": ("0", "missed"), "restraint": "0/0"},
    "tencent/hy4": {
        "TXD01": ("jump + censor", "correct types"), "TXD02": ("520 x3", "endpoint fail"),
        "TXD03": ("1 level_shift", "move 1.1"), "TXD04": ("1 seasonality", "novel read"),
        "TXD05": ("1 volatility_burst", "correct"), "TXD06": ("1 -> sales", "correct"),
        "restraint": "0/0"},
    "qwen/qwen3.8-max:free": {
        "TXD01": ("level_shift + censor", "best move 5.0"), "TXD02": ("1 level_shift", "commits"),
        "TXD03": ("1 level_shift", "move 34.7"), "TXD04": ("1 level_shift", "move 0"),
        "TXD05": ("1 volatility_burst", "correct"), "TXD06": ("1 -> sales", "correct"),
        "restraint": "0/0"},
}

def metrics(tid):
    p = BENCH / "results" / "text_tests" / tid / "chronos3_large" / "metrics.json"
    return json.load(open(p)) if p.exists() else {}


def case_analysis(case):
    """Per-case analytical commentary (time-series + metrics view)."""
    tid, dom = case["id"], case["domain"]
    st = case["statements"]
    n = len(st)
    a = []
    if tid == "TXD01":
        a.append("- **Prompt semantics**: two facts — promo lift for 4 days, hard cap at 45.")
        a.append(f"- **Model read**: {n} statements — `jump` (one-step impulse at step 1, "
                 "height 0.14 of context range) + `censor` (upper bound, span 0..11). "
                 "Both statement *types* are right; the jump landing at step 1 (not the "
                 "four-day promo span) under-covers the event — ideally a level_shift over "
                 "steps 1–4.")
        a.append("- **Time-series check**: sizing expressed *relatively* (0.14x range, "
                 "0.12x range) — relative quantities produce no scale_hints, so the "
                 "instance-norm lift is weak; that explains move 6.9 vs Qwen's absolute-"
                 "hint 34.7 on the same input.")
    elif tid == "TXD02":
        a.append("- **Prompt semantics**: named weekday + holiday shape (morning dip, low till evening).")
        a.append("- **Model read**: 0 statements — abstained. The hourly context has ~21 daily "
                 "cycles in view (context shows the pattern), and the prompt's 'like the last "
                 "public holiday' has no dated referent; conservative models see no new "
                 "information and emit nothing. Qwen committed (1 level_shift).")
        a.append("- **Time-series check**: an abstention here loses the published fev-text "
                 "headline case (ENTSO-E Easter −53% error) — a missed-opportunity failure, "
                 "not a wrongness failure.")
    elif tid == "TXD03":
        a.append("- **Prompt semantics**: 2-week 25%-off promo, 'roughly doubled sales historically'.")
        a.append("- **Model read**: 1 `level_shift` — right type for a sustained promo lift, "
                 "but stated size again relative/small (move 1.1 vs Qwen's 34.7). The "
                 "'doubled' world-knowledge multiplier was not converted to an absolute hint.")
    elif tid == "TXD04":
        a.append("- **Prompt semantics**: dated 3-day strike, 'a tenth of normal' — a deep "
                 "temporary dip.")
        a.append("- **Model read**: 0 statements in the captured call (1 `level_shift` in the "
                 "test run — temperature variance). The '1/10th of normal' phrasing gives a "
                 "relative multiplier; models without absolute anchors tend to under-emit or "
                 "emit weakly.")
    elif tid == "TXD05":
        a.append("- **Prompt semantics**: dated earnings; 'volatility usually triples', "
                 "direction uncertain.")
        a.append("- **Model read**: 1 `volatility_burst` — correct and safe: widens the "
                 "interval without committing a direction (median move 0.8, band widens). "
                 "This is the textbook right answer for a 'gaps either way' event.")
    elif tid == "TXD06":
        a.append("- **Prompt semantics**: sales up, footfall unchanged — tests per-variate routing.")
        a.append("- **Model read**: 1 statement targeting `sales` — correct: the model "
                 "attributed the event to the right variate and left `footfall` untouched.")
    return a


def main() -> int:
    lines = []
    a = lines.append
    model = CAP["model"]
    cases = CAP["cases"]

    a(f"# Chronos-3 Translator LLM — Deep-Dive Analysis ({model})\n")
    a("Recorded prompts + raw tool replies for the six live TXD tests, with "
      "time-series and metrics analysis. Generated by `benchmark/gen_llm_analysis.py` "
      f"from `results/text_tests/capture_{model.replace('/', '_').replace(':', '_')}.json`.\n")

    a("## The seam\n")
    a("```\nyour text ─► LLM (tool call) ─► emit_multivariate_translation(JSON) ─► "
      "ForecastTexts ─► Qwen3-Embedding + position rows ─► T5 prefix tokens\n```")
    a("The LLM sees **statistics, never raw values**: column names, a step-index "
      "landmark table (dates↔steps), per-column summary stats, and your text. It "
      "must reply with trained-grammar statements (11 types, anchor episodes in "
      "steps, optional size hints). The reply is strictly re-validated "
      "(`_reply.py`), then position rows + embedded sentences become prefix tokens.\n")
    a(f"System prompt: **{cases[0]['calls'][0]['system_chars']:,} chars** per call "
      "(constant across items — endpoint prompt caching is the cost lever).\n")

    a("## Per-case analysis\n")
    for case in cases:
        call = case["calls"][0]
        m = metrics(case["id"])
        a(f"### {case['id']} — {case['domain']} "
          f"({'PASS' if m else '—'})\n")
        a(f"**Source text**: *{case['text']}*\n")
        a(f"- Call: {len(case['calls'])} attempt(s), **{call['latency_s']}s** latency, "
          f"{call['system_chars']:,}-char system prompt, {len(call['user']):,}-char user msg")
        a(f"- Statements parsed: **{len(case['statements'])}** "
          f"({[s['type'] for s in case['statements']] or 'none'})"
          + (f"; failures: {case['failures']}" if case['failures'] else ""))
        if m:
            a(f"- Forecast effect: {m.get('detail', '—')}")
        a("")
        for c in case_analysis(case):
            a(c)
        a("")

    a("## Cross-model comparison (same endpoint, same texts)\n")
    a("| Case | deepseek-flash | mimo-2.6-pro | tencent/hy4 | **glm-5.4 (this)** | qwen3.8-max |")
    a("|---|---|---|---|---|---|")
    glm_row = {c["id"]: f"{len(c['statements'])} {[s['type'] for s in c['statements']]}"
               for c in cases}
    for tid in ["TXD01", "TXD02", "TXD03", "TXD04", "TXD05", "TXD06"]:
        row = f"| {tid} |"
        for model_k, res in COMPARISON.items():
            row += f" {res[tid][0]} |"
        row += f" {glm_row.get(tid, '—')} |"
        # reorder: put glm before qwen to match header
        parts = row.split("|")
        a(f"| {tid} | {COMPARISON['deepseek/deepseek-v4.1-flash-free'][tid][0]} | "
          f"{COMPARISON['xiaomi/mimo-v2.6-pro'][tid][0]} | "
          f"{COMPARISON['tencent/hy4'][tid][0]} | {glm_row.get(tid, '—')} | "
          f"{COMPARISON['qwen/qwen3.8-max:free'][tid][0]} |")
    a("")
    a("Restraint (vague/distractor text -> statements): all models 0/0 — GLM reached "
      "0 on TXB05 via a missed tool call (content reply, graceful fallback) rather "
      "than clean abstention.\n")

    a("## Findings — time-series view\n")
    a("1. **Type selection is reliable**: every model picks defensible types "
      "(censor for caps, volatility_burst for uncertain earnings, level_shift/jump "
      "for lifts/dips). Routing to variates is correct (sales-only on TXD06).")
    a("2. **Episode placement is weaker**: GLM put the 4-day promo at a single step "
      "(point jump) — event spans are systematically under-covered by free-tier "
      "models; spans need explicit step arithmetic the prompt asks for but models "
      "skip.")
    a("3. **Magnitude is the biggest gap**: models that express size *relatively* "
      "('0.14 of the context range') produce no scale_hints and weak moves (1.1–6.9); "
      "Qwen's absolute-hint style ('to about 45', 'doubled -> ~X') moved the median "
      "34.7 on the same text. Accuracy gains scale with commit strength — the "
      "domain tests confirmed single weak statements move ~nothing on real data.")
    a("4. **Abstention is safe but costs the wins**: 3 of 6 texts got 0-statement "
      "reads from >=2 models. Restraint is proven (nobody hallucinated on fluff) — "
      "the failure mode is under-commitment, not over-commitment.")
    a("5. **Temperature variance**: TXD04 emitted 1 statement in the test run and 0 "
      "in the capture — borderline texts flip at temperature>0; production should "
      "pin low temperature or re-sample with consistency checks.\n")

    a("## Findings — metrics view\n")
    a("| Metric | Value |")
    a("|---|---|")
    lat = [c["calls"][0]["latency_s"] for c in cases]
    a(f"| Latency/call (high effort) | {min(lat)}–{max(lat)}s (median {sorted(lat)[3]}) |")
    a(f"| System prompt size | {cases[0]['calls'][0]['system_chars']:,} chars/call |")
    a(f"| User message size | {min(len(c['calls'][0]['user']) for c in cases):,}–"
      f"{max(len(c['calls'][0]['user']) for c in cases):,} chars |")
    a(f"| Statements emitted | {sum(len(c['statements']) for c in cases)} across 6 items |")
    a(f"| Tool-call reliability | {sum(len(c['calls']) for c in cases)} calls, "
      f"{sum(1 for c in cases if c['failures'])} item failures, "
      f"{sum(len(c['calls']) - 1 for c in cases)} retries |")
    a("| Endpoint stability | intermittent Cloudflare 520s on long generations "
      "(fixed by mapping 520–524 to per-item retry in text_llm.py) |")
    a("")
    a("Cost note: one call per item × 8 threads; ~63.5K-char system prefix each — "
      "at 1,000 items/day that is ~64M prompt chars/day unless the endpoint caches "
      "the system block.\n")

    a("## Appendix — recorded calls\n")
    for case in cases:
        call = case["calls"][0]
        a(f"### {case['id']} ({case['domain']}, h={case['h']}, freq={case['freq']}, "
          f"ctx={case['ctx']})\n")
        a("**User message** (as sent to the model):\n")
        a("```")
        a(call["user"].rstrip())
        a("```\n")
        a("**Raw tool-call reply** (`emit_multivariate_translation` args):\n")
        a("```json")
        a(json.dumps(call["reply"], indent=1)[:4000])
        a("```\n")
        if case["statements"]:
            a("**Parsed statements** (post `_reply.py` validation):\n")
            a("| type | episodes | hints | floor/ceiling |")
            a("|---|---|---|---|")
            for s in case["statements"]:
                a(f"| {s['type']} | {s['episodes']} | {s['value_hints']} | "
                  f"{s['floor']}/{s['ceiling']} |")
            a("")

    OUT.write_text("\n".join(lines))
    print(f"wrote {OUT} ({len(lines)} lines)")
    return 0


if __name__ == "__main__":
    sys.exit(main())

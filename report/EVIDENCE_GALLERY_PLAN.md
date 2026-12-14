# Plan: "Evidence Gallery" page — 20 charts with toggleable reasoning

## Objective
A new nav page in `report/index.html` that presents the 20 most informative charts
from the benchmark data in one place. Each chart has an expandable "reasoning"
section explaining what it shows, the terms used, and why it matters — aimed at a
business reader who has finished the educational pages.

## Page name
**"Evidence Gallery"** — nav title `Evidence Gallery`, subtitle "20 charts, decoded".
Placed after "Metrics in the Wild" (position 5) — the reader has been educated first,
then sees the full evidence.

## The show/hide control — decision
Use the native HTML **`<details>` + `<summary>`** disclosure element:

- It is *the* standard control for this job (W3C disclosure widget) — no custom JS,
  works without React state, keyboard-accessible, and print-CSS can force `open`
  so exports show everything.
- Styled as a subtle blue "▶ Why this matters — terms explained" bar per card.
- Plus one page-level **"Expand all / Collapse all"** button (two lines of JS
  toggling `open` on every `details`) for readers who want the full text linearly.

Alternatives rejected: custom accordion component (needs JS, reinvents native
behavior); hover tooltips (unreadable for long reasoning, bad on mobile);
side-by-side layout (reasoning too long for split view).

## Chart inventory (20), grouped

| # | Chart | Type | Data source | Lesson |
|---|-------|------|-------------|--------|
| **A. Accuracy & honesty** ||||
| 1 | Domain MASE, T vs C | grouped bar | domain_benchmark | Point accuracy ~tied on real data |
| 2 | Mean vs median MASE/domain | diverging bar | R01 | Averages hide skew; medians resist it |
| 3 | Win-rate per domain | diverging bar vs 50% | R05 | Only retail clears coin-flip |
| 4 | Win-rate × p-value scatter | scatter, p<0.05 zone | R05 | Which differences are real vs luck |
| 5 | PICP@80 coverage | bar vs 0.80 line | domain_benchmark | Band honesty per domain |
| 6 | MASE × PICP scatter | quadrant scatter | domain_benchmark | Same accuracy ≠ same honesty |
| 7 | WQL per domain, log axis | bar (log y) | domain_benchmark | Sparse-series outliers explode means |
| 8 | Head-to-head MASE per cell | grouped bar | quality_head2head | 6 cells incl. 2 real series |
| 9 | Context-sweep MASE lines | line | F08 | Long history helps C, flat for T |
| **B. Speed & economics** ||||
| 10 | Latency per domain | grouped bar | domain_benchmark | ~10–18× gap, consistent |
| 11 | Context-sweep latency | line (log y) | F08 | Cost scales differently |
| 12 | Throughput vs batch size | line | F22 | T saturates ~10/s; C stuck ~1/s |
| 13 | Memory + params footprint | bar | F01 + spec | 7.4 GB vs 1.1 GB RSS |
| 14 | Cost projection | bar (log y) | derived | Hours per 1K–100K forecasts |
| **C. Horizons** ||||
| 15 | Horizon scaling MASE+latency | dual-axis line | F09 | Accuracy degrades; cost grows |
| 16 | H=2048 MASE | bar | F10 | T works where C can't reach |
| **D. Features** ||||
| 17 | Covariate backtest per window | grouped bar | R02 | −60% on both, all 3 windows |
| 18 | Cross-learning MASE vs ctx | line | R04 + E03 | −31% at ctx≤96, neutral at 512 |
| 19 | Symmetric-avg latency vs WQL | paired bars | F14 | 2× cost buys honesty, not accuracy |
| 20 | Aggregate forecast band | line + q10–q90 band | E04 | Calibrated totals — unique to C |

## Reasoning block structure (per card)
Each `<details>` contains a short consistent block:
1. **What it shows** — one sentence in business words
2. **Terms used** — inline definitions of every metric/term on that chart
3. **How to read / what it means** — the takeaway + the caveat

## Implementation notes
- Add `Gallery` component to `/tmp/report_build/app.jsx`; register in `PAGES`
  at position 5. Recompile via esbuild, swap the `/* app */` script block in
  `report/index.html` (established rebuild pipeline).
- Chart data hard-coded from `benchmark/results/**/metrics.json` (same as
  existing pages — report is standalone, no fetch).
- CSS additions: `details.why` styling + `.gal-note` numbering; ~40 lines, added
  to the existing `<style>` block; `@media print` forces `details{open}`.
- Performance: 20 ECharts canvases init on mount — acceptable (~200ms total);
  lazy-init via IntersectionObserver if janky (note as fallback).
- Mobile: existing responsive CSS covers new cards; tables/charts scroll
  horizontally under 900px automatically.
- Then verify render in preview, commit, push.

## Out of scope
- No new benchmark runs — gallery reuses existing measured data only.
- Chronos text-conditioning remains excluded (per user direction).

"""Capture live translator prompts + raw replies for the analysis report.

Runs translate_df for each TXD domain text with OpenAITranslator wrapped to
record (system, user, reply-json, attempts) per item, plus the forecast deltas.
Emits results/text_tests/capture_<model_tag>.json.

Run: OPENAI_MODEL=z-ai/glm-5.4 python benchmark/capture_text_llm.py
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from lib import load_airpassengers
from text_llm import OpenAITranslator

ROOT = Path(__file__).parent
RESULTS = ROOT / "results" / "text_tests"

# the exact source texts used by TXD01–06
CASES = [
    ("TXD01", "retail", dict(
        text="A promotion lifts sales for four days next week; a warehouse cap "
             "keeps the series under 45 throughout.",
        freq="W", h=12, ctx=200, cols=None)),
    ("TXD02", "energy", dict(
        text="Monday is a public holiday; demand dips in the morning and stays "
             "low until evening, like the last public holiday.",
        freq="h", h=24, ctx=512, cols=None)),
    ("TXD03", "retail", dict(
        text="A two-week 25%-off promotion starts next week; promos of that size "
             "roughly doubled sales in the past.",
        freq="W", h=12, ctx=200, cols=None)),
    ("TXD04", "transport", dict(
        text="A transit strike runs Wednesday through Friday; ridership is about "
             "a tenth of normal on strike days.",
        freq="h", h=24, ctx=512, cols=None)),
    ("TXD05", "stocks", dict(
        text="Quarterly earnings land Thursday after the close; volatility usually "
             "triples for a day and the price gaps either way.",
        freq="B", h=24, ctx=512, cols=None)),
    ("TXD06", "multivar", dict(
        text="A week-long marketing push lifts sales while footfall is unchanged.",
        freq="D", h=14, ctx=200, cols=["sales", "footfall"])),
]


def domain_loader(name):
    import importlib.util

    spec = importlib.util.spec_from_file_location("run_domains", ROOT / "run_domains.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return {
        "stocks": mod.stocks,
        "energy": lambda: mod.chronos_ds("monash_electricity_hourly", season=24),
        "transport": lambda: mod.chronos_ds("uber_tlc_hourly", season=24),
        "retail": lambda: mod.chronos_ds("dominick", ctx=200, h=12, season=52),
    }[name]()


def build_df(case):
    tid, dom, c = case
    if dom == "multivar":
        rng = np.random.default_rng(30)
        ts = pd.date_range("2025-01-01", periods=c["ctx"], freq="D")
        return pd.DataFrame({"item_id": "A", "timestamp": ts,
                             "sales": 50 + rng.normal(0, 3, c["ctx"]).cumsum() / 5,
                             "footfall": 100 + rng.normal(0, 5, c["ctx"]).cumsum() / 5})
    d = domain_loader(dom)
    _, y, _ = d["items"][0]
    y = np.nan_to_num(np.asarray(y, float)[-c["ctx"] - c["h"]: -c["h"]])
    return pd.DataFrame({"item_id": "A",
                         "timestamp": pd.date_range("2000-01-01", periods=c["ctx"], freq=c["freq"]),
                         "target": y})


class RecordingTranslator(OpenAITranslator):
    """OpenAITranslator that records (system, user, reply) per _complete call."""

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.calls: list[dict] = []

    def _complete(self, system, user, tool):
        t0 = time.time()
        err, reply = None, None
        try:
            reply = super()._complete(system, user, tool)
            return reply
        except Exception as e:
            err = f"{type(e).__name__}: {e}"[:300]
            raise
        finally:
            self.calls.append({
                "system_chars": sum(len(s) for s in system),
                "user": user, "reply": reply, "error": err,
                "latency_s": round(time.time() - t0, 1)})


def main() -> int:
    model = os.environ.get("OPENAI_MODEL", "z-ai/glm-5.4")
    tag = model.replace("/", "_").replace(":", "_")
    tr = RecordingTranslator(model, context_length=512, max_workers=1, timeout=600,
                             extra_body={"reasoning_effort": os.environ["OPENAI_REASONING_EFFORT"]}
                             if os.environ.get("OPENAI_REASONING_EFFORT") else None)
    out = {"model": model, "effort": os.environ.get("OPENAI_REASONING_EFFORT"), "cases": []}
    for case in CASES:
        tid, dom, c = case
        df = build_df(case)
        tr.calls.clear()
        for attempt in range(4):
            try:
                texts = tr.translate_df(df, text={"A": c["text"]}, prediction_length=c["h"],
                                        freq=c["freq"], target=c["cols"] or "target")
                break
            except Exception as e:
                if attempt == 3:
                    raise
                print(f"{tid}: attempt {attempt + 1} failed ({type(e).__name__}), retrying")
                time.sleep(60)
        item = texts.items.get("A")
        stmts = ([{"type": s.type, "sentence": s.sentence, "episodes": s.episodes,
                   "variate": s.variate, "value_hints": s.value_hints,
                   "floor": s.floor, "ceiling": s.ceiling} for s in item.statements]
                 if item else [])
        out["cases"].append({
            "id": tid, "domain": dom, "text": c["text"], "freq": c["freq"], "h": c["h"],
            "ctx": c["ctx"], "calls": list(tr.calls),
            "failures": {k: str(v)[:300] for k, v in texts.failures.items()},
            "statements": stmts})
        print(f"{tid}: {len(stmts)} statements, {len(tr.calls)} calls, "
              f"{len(texts.failures)} failures")
    p = RESULTS / f"capture_{tag}.json"
    p.write_text(json.dumps(out, indent=1, default=str))
    print(f"wrote {p}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

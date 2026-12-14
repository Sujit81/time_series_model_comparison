"""SML03: does amazon/chronos-3-tiny inherit the text-conditioning channel?

config.json carries text_config (embed_dim 1024, Qwen3-Embedding-0.6B,
text_version 1) — identical keys to chronos-3-large. This script checks the
channel end-to-end on the tiny checkpoint:

  C1  pipe.text_encoder loads (Qwen3 weights present)
  C2  predict_df(text=…) changes the median forecast vs no-text
  C3  a censor ceiling (45) clips every quantile in the window

Run: .venv/bin/python benchmark/test_tiny_text.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from lib import Timer, save_metrics
from text_llm import ScriptedTranslator
from test_text_llm import CANNED_REPLY, make_df

CKPT = "amazon/chronos-3-tiny"
H = 14


def main() -> int:
    df = make_df()
    tr = ScriptedTranslator(CANNED_REPLY, context_length=512, max_workers=2)
    texts = tr.translate_df(
        df,
        text={"A": "A promotion lifts sales for four days next week; a warehouse cap "
                   "keeps it under 45.", "B": ""},
        prediction_length=H, freq="D")
    statements = len(texts.items["A"].statements)

    from chronos import Chronos3Pipeline
    with Timer() as t_load:
        pipe = Chronos3Pipeline.from_pretrained(CKPT, device_map="cpu")
    has_encoder = getattr(pipe, "text_encoder", None) is not None
    print(f"loaded {CKPT} in {t_load.s:.1f}s; text_encoder={has_encoder}")

    base = pipe.predict_df(df, prediction_length=H, freq="D", quantile_levels=[0.5])
    pred = pipe.predict_df(df, prediction_length=H, freq="D", text=texts,
                           quantile_levels=[0.1, 0.5, 0.9])
    a_text = pred[pred["item_id"] == "A"].sort_values("timestamp")
    a_base = base[base["item_id"] == "A"].sort_values("timestamp")
    moved = float(np.abs(a_text["0.5"].to_numpy() - a_base["0.5"].to_numpy()).max())
    qmax = float(a_text[["0.1", "0.5", "0.9"]].to_numpy().max())

    res = {
        "checkpoint": CKPT,
        "text_encoder_present": bool(has_encoder),
        "statements_parsed": statements,
        "text_changes_forecast": bool(moved > 1e-3),
        "max_median_move": round(moved, 3),
        "ceiling_clipped_45": bool(qmax <= 45.0 + 1e-6),
        "load_s": round(t_load.s, 1),
    }
    print(res)
    save_metrics("test_tiny_text", "chronos3_tiny", res)
    return 0 if (has_encoder and moved > 1e-3 and qmax <= 45.0001) else 1


if __name__ == "__main__":
    sys.exit(main())

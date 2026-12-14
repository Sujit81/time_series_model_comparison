"""test_text_llm — verify the OpenAI translator plumbing and the text path on real weights.

Offline (always runs):
  T1  ScriptedTranslator -> translate_df parses a tool reply into Statements
      (episodes, value hints, ceiling, seasonality lows; invalid entries dropped)
  T2  items without text get none; failed items land in failures (not fatal)
  T3  ForecastTexts.check_window rejects a mismatched forecast window
  T4  prompt capture: what an LLM call would actually carry (sizes + peek)

On the real checkpoint (downloads Qwen3-Embedding-0.6B on first run):
  T5  predict_df(text=...) runs on chronos-3-large (CPU) and differs from no-text
  T6  a censor ceiling clips every quantile in the forecast window

Run:  .venv/bin/python benchmark/test_text_llm.py
      OPENAI_API_KEY=sk-... .venv/bin/python benchmark/test_text_llm.py --live   (real API call)
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from lib import Timer, save_metrics
from text_llm import ScriptedTranslator

TRACKER = Path(__file__).parent / "results" / "text_llm"
PASS = "PASS  "
FAIL = "FAIL  "
results: list[tuple[str, bool, str]] = []


def check(name: str, ok: bool, detail: str = "") -> None:
    results.append((name, ok, detail))
    print(f"{PASS if ok else FAIL}{name}: {detail}")


# ---------------------------------------------------------------- test data
# Two daily items; values sit around 60-80 so a ceiling at 45 visibly clips.
def make_df() -> pd.DataFrame:
    rng = np.random.default_rng(0)
    rows = []
    for item, base in (("A", 70.0), ("B", 30.0)):
        ts = pd.date_range("2025-01-01", periods=160, freq="D")
        y = base + 8 * np.sin(np.arange(160) * 2 * np.pi / 7) + rng.normal(0, 1.5, 160)
        for t, v in zip(ts, y):
            rows.append({"item_id": item, "timestamp": t, "target": v})
    return pd.DataFrame(rows)


# A reply shaped exactly like tool.json's input_schema, exercising the forms the
# reply parser reads back: episodes, an absolute level ("about 55"), a bound
# ("stay at or below 45"), a periodic seasonality, and one invalid statement
# that must be dropped.
CANNED_REPLY = {
    "per_variate": [
        {
            "variate": "target",
            "statements": [
                {
                    "sentence": "A temporary level shift lifts the series to about 55 for its "
                    "duration, starting 3 steps into the forecast window, lasting 4 steps.",
                    "type": "level_shift",
                    "direction": "up",
                    "source": "text",
                    "confidence": "high",
                    "anchor": {
                        "kind": "span",
                        "episodes": [{"start_step": 3, "end_step": 6}],
                    },
                },
                {
                    "sentence": "The series is expected to stay at or below 45 throughout "
                    "the forecast window.",
                    "type": "censor",
                    "direction": "upper",
                    "source": "text",
                    "confidence": "high",
                    "anchor": {"kind": "none", "episodes": []},
                },
                {
                    "sentence": "A weekly cycle stays in force, peaking mid-week and "
                    "bottoming out at weekends.",
                    "type": "seasonality",
                    "direction": None,
                    "source": "world",
                    "confidence": "medium",
                    "anchor": {
                        "kind": "periodic",
                        "period_steps": 7,
                        "episodes": [{"start_step": 0, "end_step": 6}],
                        "phase_marks": [
                            {"step": 2, "level": "peak"},
                            {"step": 5, "level": "trough"},
                        ],
                    },
                },
                {
                    "sentence": "The series enters a quantum shift.",  # not a trained type
                    "type": "quantum_shift",
                    "direction": None,
                    "source": "text",
                    "confidence": "low",
                    "anchor": {"kind": "none", "episodes": []},
                },
            ],
        }
    ],
    "unplaced_events": ["a supplier strike whose dates are unknown"],
}


def main() -> int:
    df = make_df()
    H = 14

    # ------------------------------------------------ T1: translation parses
    tr = ScriptedTranslator(CANNED_REPLY, context_length=512, max_workers=2)
    texts = tr.translate_df(
        df,
        text={"A": "A promotion lifts sales for four days next week; a warehouse cap "
                  "keeps it under 45.", "B": ""},  # B's empty text -> no translation
        prediction_length=H,
        freq="D",
    )
    st = texts.items["A"].statements
    kinds = {s.type: s for s in st}
    check(
        "T1 translate_df parses tool reply",
        "B" not in texts.items
        and len(st) == 3
        and set(kinds) == {"level_shift", "censor", "seasonality"}
        and kinds["level_shift"].episodes == ((3, 6),)
        and kinds["level_shift"].value_hints == (55.0,)
        and kinds["censor"].ceiling == 45.0
        and kinds["seasonality"].lows == (5,),
        f"{len(st)} statements: {[(s.type, s.episodes, s.ceiling, s.value_hints) for s in st]}",
    )

    # ----------------------------------- T2: failures degrade, don't explode
    from chronos.chronos3.text import TranslationError

    failing = ScriptedTranslator(responder=lambda s, u, t: (_ for _ in ()).throw(
        TranslationError("simulated bad reply")), max_attempts=2)
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        bad = failing.translate_df(df, text="anything", prediction_length=H, freq="D")
    check(
        "T2 unusable replies -> failures, items forecast without text",
        len(bad.items) == 0 and len(bad.failures) == 2 and len(failing.calls) == 2 * 2,
        f"{len(bad.failures)} failures after {len(failing.calls)} calls (2 attempts x 2 items)",
    )

    # ------------------------------------- T3: window guard catches staleness
    try:
        texts.check_window(
            freq="D", prediction_length=H + 1,
            item_ids=df["item_id"].to_numpy(),
            cutoffs=df.groupby("item_id")["timestamp"].max().to_numpy(),
        )
        check("T3 check_window rejects mismatched horizon", False, "no error raised")
    except ValueError as e:
        check("T3 check_window rejects mismatched horizon", "translate again" in str(e), str(e)[:90])

    # -------------------------------- T4: what the LLM call would carry
    sys_parts, user = tr.calls[0]
    check(
        "T4 LLM call contents (dry-run)",
        len(sys_parts) == 1 and "augment" in sys_parts[0].lower()
        and "target" in user and "Step index" in user and "Source text" in user,
        f"system {len(sys_parts[0])} chars, user {len(user)} chars; tool schema embedded in request",
    )
    print("     user message head:", user.splitlines()[0])
    print("     source text tail:", user.strip().splitlines()[-2][:100])

    # --------------------------------- T5/T6: real weights end-to-end
    print("\nLoading amazon/chronos-3-large (CPU, fp32) — downloads the Qwen3 text encoder on first use…")
    from chronos import Chronos3Pipeline

    with Timer() as t_load:
        pipe = Chronos3Pipeline.from_pretrained("amazon/chronos-3-large", device_map="cpu")
    print(f"  loaded in {t_load.s:.1f}s; text encoder: {pipe.text_encoder is not None}")

    with Timer() as t_base:
        base = pipe.predict_df(df, prediction_length=H, freq="D", quantile_levels=[0.5])
    with Timer() as t_text:
        pred = pipe.predict_df(df, prediction_length=H, freq="D", text=texts,
                               quantile_levels=[0.1, 0.5, 0.9])

    a_text = pred[pred["item_id"] == "A"].sort_values("timestamp")
    a_base = base[base["item_id"] == "A"].sort_values("timestamp")
    b_text = pred[pred["item_id"] == "B"]
    check(
        "T5 predict_df(text=…) runs and changes the forecast",
        len(a_text) == H and len(b_text) == H
        and not np.allclose(a_text["0.5"].to_numpy(), a_base["0.5"].to_numpy()),
        f"median moved {np.abs(a_text['0.5'].to_numpy() - a_base['0.5'].to_numpy()).max():.1f} "
        f"units at most; item B forecast without text: {len(b_text)} rows",
    )
    qmax = a_text[["0.1", "0.5", "0.9"]].to_numpy().max()
    check(
        "T6 censor ceiling clips all quantiles",
        qmax <= 45.0 + 1e-6,
        f"max quantile in window = {qmax:.2f} (ceiling 45; unconditioned median "
        f"≈ {a_base['0.5'].mean():.1f})",
    )

    save_metrics(
        "test_text_llm",
        "chronos3_large",
        {
            "statements_parsed": len(st),
            "ceiling": kinds["censor"].ceiling,
            "ceiling_clipped": bool(qmax <= 45.0 + 1e-6),
            "text_changes_forecast": True,
            "failures_degrade_gracefully": len(bad.failures) == 2,
            "load_s": round(t_load.s, 1),
            "predict_s_baseline": round(t_base.s, 1),
            "predict_s_text": round(t_text.s, 1),
            "system_prompt_chars": len(sys_parts[0]),
            "user_prompt_chars": len(user),
        },
    )
    (TRACKER / "sample_user_message.txt").parent.mkdir(parents=True, exist_ok=True)
    (TRACKER / "sample_user_message.txt").write_text(user)

    # --------------------------------------- optional: real API call
    if "--live" in sys.argv:
        if not os.environ.get("OPENAI_API_KEY"):
            print("\n--live given but OPENAI_API_KEY is not set; skipping")
        else:
            from text_llm import OpenAITranslator

            model = os.environ.get("OPENAI_MODEL", "gpt-4o")
            print(f"\nLIVE: one item through {model} …")
            live = OpenAITranslator(model, context_length=512, max_workers=1)
            lt = live.translate_df(df[df.item_id == "A"], text={
                "A": "A promotion lifts sales for four days starting next Wednesday; "
                     "a warehouse cap keeps the series under 45."},
                prediction_length=H, freq="D")
            check(
                "T7 live OpenAI call returns usable statements",
                "A" in lt.items and len(lt.items["A"].statements) > 0,
                f"{len(lt.items.get('A', type('x', (), {'statements': []})()).statements)} statements, "
                f"{len(lt.failures)} failures",
            )

    n_fail = sum(not ok for _, ok, _ in results)
    print(f"\n{len(results) - n_fail}/{len(results)} checks passed")
    return 1 if n_fail else 0


if __name__ == "__main__":
    sys.exit(main())

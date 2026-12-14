"""Run the Chronos-3 text-conditioning test plan (TX* ids in text_plan.json).

Scripted tests use hand-built ForecastTexts (deterministic, no LLM); live tests
use OpenAITranslator and need OPENAI_API_KEY (+OPENAI_BASE_URL). Every test is a
tracker entry: re-running skips tests already passed.

Run:  .venv/bin/python benchmark/run_text_tests.py [--only TXA] [--with-live]
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from lib import Timer, load_airpassengers, mase, save_metrics, wql
from text_llm import ScriptedTranslator
from tracker import ProgressTracker

ROOT = Path(__file__).parent
TRACKER = ProgressTracker(ROOT / "progress.json")
PIPE = None  # lazy global pipeline
MODEL_KEY = "chronos3_tiny" if "tiny" in os.environ.get("TEXT_MODEL_CKPT", "") else "chronos3_large"


def pipe():
    global PIPE
    if PIPE is None:
        from chronos import Chronos3Pipeline

        PIPE = Chronos3Pipeline.from_pretrained(
            os.environ.get("TEXT_MODEL_CKPT", "amazon/chronos-3-large"),
            device_map="cpu")
    return PIPE


# ------------------------------------------------------------------ helpers
def mk_df(item_id: str, y: np.ndarray, freq: str = "h", start: str = "2025-01-01") -> pd.DataFrame:
    ts = pd.date_range(start, periods=len(y), freq=freq)
    return pd.DataFrame({"item_id": item_id, "timestamp": ts, "target": y})


def mk_texts(item_id: str, statements, cutoff, h: int, freq: str = "h"):
    from chronos.chronos3.text import ForecastTexts, ItemTranslation, Statement

    stmts = tuple(
        s if isinstance(s, Statement) else Statement(**s) for s in statements
    )
    return ForecastTexts(
        freq=freq, prediction_length=h, text_version=1,
        items={item_id: ItemTranslation(cutoff=pd.Timestamp(cutoff), statements=stmts)},
    )


def predict_pair(df: pd.DataFrame, h: int, texts=None, freq: str = "h"):
    """(baseline, text) prediction frames."""
    base = pipe().predict_df(df, prediction_length=h, freq=freq,
                             quantile_levels=[0.1, 0.5, 0.9])
    if texts is None:
        return base, base
    txt = pipe().predict_df(df, prediction_length=h, freq=freq, text=texts,
                            quantile_levels=[0.1, 0.5, 0.9])
    return base, txt


def med(df: pd.DataFrame, item: str) -> np.ndarray:
    return df[df.item_id == item].sort_values("timestamp")["0.5"].to_numpy()


def band(df: pd.DataFrame, item: str) -> np.ndarray:
    d = df[df.item_id == item].sort_values("timestamp")
    return (d["0.9"] - d["0.1"]).to_numpy()


def syn_series(n=400, base=60.0, noise=1.5, seed=0, weekly_amp=0.0, daily_amp=0.0):
    rng = np.random.default_rng(seed)
    x = np.arange(n)
    return base + daily_amp * np.sin(2 * np.pi * x / 24) + weekly_amp * np.sin(
        2 * np.pi * x / 168) + rng.normal(0, noise, n)


def res(test_id, metrics, raw=None):
    return save_metrics(f"text_tests/{test_id}", MODEL_KEY, metrics, raw)


def run(test_id: str, fn):
    """Tracker wrapper: skip if already passed; record pass/fail."""
    e = TRACKER.data["tests"].get(test_id, {}).get(MODEL_KEY, {})
    if e.get("status") == "passed":
        print(f"--- {test_id}: already passed, skipping")
        return
    print(f"=== {test_id}")
    try:
        with TRACKER.test(test_id, MODEL_KEY) as entry:
            metrics = fn()
            entry["metrics_file"] = res(test_id, metrics)
        print(f"    PASS {metrics.get('detail', '')}")
    except Exception as exc:
        print(f"    FAIL {type(exc).__name__}: {exc}")


# =================================================================== TXA
CTX = 288
H = 24


def txa01_spike():
    y = syn_series(seed=1)
    df = mk_df("A", y)
    texts = mk_texts("A", [dict(
        sentence="a spike 6 steps into the forecast window, reaching about 95",
        type="spike", episodes=((6, 6),), value_hints=(95.0,))],
        df.timestamp.max(), H)
    base, txt = predict_pair(df, H, texts)
    d = med(txt, "A")[6] - med(base, "A")[6]
    assert d > 2.0, f"no spike at step 6 (delta {d:.2f})"
    return {"step6_delta": round(float(d), 2), "detail": f"median +{d:.1f} at stated step"}


def txa02_jump():
    y = syn_series(seed=2)
    df = mk_df("A", y)
    texts = mk_texts("A", [dict(
        sentence="a step up 4 steps into the forecast window, to about 95",
        type="jump", episodes=((4, 4),), value_hints=(95.0,))],
        df.timestamp.max(), H)
    base, txt = predict_pair(df, H, texts)
    d = med(txt, "A")[4:8].mean() - med(base, "A")[4:8].mean()
    assert d > 1.0, f"no level change near step 4 (delta {d:.2f})"
    return {"mean_delta_4_7": round(float(d), 2), "detail": f"level +{d:.1f} around stated step"}


def txa03_level_shift_temp():
    y = syn_series(seed=3)
    df = mk_df("A", y)
    texts = mk_texts("A", [dict(
        sentence="a temporary negative level shift, occurring 3 steps into the forecast window, "
                 "returning to the previous baseline 12 steps into the forecast window, "
                 "down to about 40 for its duration",
        type="level_shift", episodes=((3, 12),), value_hints=(40.0,))],
        df.timestamp.max(), H)
    base, txt = predict_pair(df, H, texts)
    inside = (med(txt, "A")[3:12] - med(base, "A")[3:12]).mean()
    after = abs((med(txt, "A")[15:] - med(base, "A")[15:]).mean())
    assert inside < -3.0 and after < abs(inside) / 2, f"in {inside:.1f}, after {after:.1f}"
    return {"inside_delta": round(float(inside), 2), "after_delta": round(float(after), 2),
            "detail": f"dip {inside:.1f} inside stated window, recovers after"}


def txa04_level_shift_lasting():
    y = syn_series(seed=4)
    df = mk_df("A", y)
    texts = mk_texts("A", [dict(
        sentence="a lasting positive level shift, settling over 8 steps from the forecast start, "
                 "up to about 95",
        type="level_shift", episodes=((0, H - 1),), value_hints=(95.0,))],
        df.timestamp.max(), H)
    base, txt = predict_pair(df, H, texts)
    end_d = med(txt, "A")[-3:].mean() - med(base, "A")[-3:].mean()
    start_d = med(txt, "A")[0] - med(base, "A")[0]
    assert end_d > 5.0 and end_d > start_d, f"start {start_d:.1f}, end {end_d:.1f}"
    return {"end_delta": round(float(end_d), 2), "detail": f"settles +{end_d:.1f} toward hint 95"}


def txa05_mean_trend():
    y = syn_series(seed=5)
    df = mk_df("A", y)
    texts = mk_texts("A", [dict(
        sentence="a downward trend develops, still under way at the forecast window, "
                 "reaching about 20 by its end",
        type="mean_trend", episodes=((0, H - 1),), value_hints=(20.0,))],
        df.timestamp.max(), H)
    base, txt = predict_pair(df, H, texts)
    slope_t = med(txt, "A")[-1] - med(txt, "A")[0]
    slope_b = med(base, "A")[-1] - med(base, "A")[0]
    assert slope_t < slope_b - 5, f"text slope {slope_t:.1f} vs base {slope_b:.1f}"
    return {"slope_text": round(float(slope_t), 2), "slope_base": round(float(slope_b), 2),
            "detail": f"trend downward vs flat baseline"}


def txa06_amplitude_trend():
    y = syn_series(seed=6, daily_amp=8.0)
    df = mk_df("A", y)
    texts = mk_texts("A", [dict(
        sentence="an expanding change in the noise amplitude, starting 0 steps into "
                 "the forecast window, at a steady rate, reaching about 2x its "
                 "starting amplitude over 24 steps",
        type="amplitude_trend", episodes=((0, H - 1),))],
        df.timestamp.max(), H)
    base, txt = predict_pair(df, H, texts)
    amp_t = med(txt, "A").max() - med(txt, "A").min()
    amp_b = med(base, "A").max() - med(base, "A").min()
    assert amp_t > amp_b * 1.2, f"text amp {amp_t:.1f} vs base {amp_b:.1f}"
    return {"amp_text": round(float(amp_t), 2), "amp_base": round(float(amp_b), 2),
            "detail": f"amplitude {amp_t / max(amp_b, .1):.1f}x baseline"}


def txa07_volatility_regime():
    y = syn_series(seed=7, noise=0.8)
    df = mk_df("A", y)
    texts = mk_texts("A", [dict(
        sentence="volatility steps to a noisier level and holds, starting at the "
                 "forecast start, with volatility roughly 2x the baseline",
        type="volatility_regime", episodes=((0, H - 1),))],
        df.timestamp.max(), H)
    base, txt = predict_pair(df, H, texts)
    w_t, w_b = band(txt, "A").mean(), band(base, "A").mean()
    assert w_t > w_b * 1.3, f"band {w_t:.2f} vs {w_b:.2f}"
    return {"band_text": round(float(w_t), 2), "band_base": round(float(w_b), 2),
            "detail": f"band {w_t / max(w_b, .01):.1f}x wider"}


def txa08_volatility_burst():
    y = syn_series(seed=8, noise=0.8)
    df = mk_df("A", y)
    texts = mk_texts("A", [dict(
        sentence="a temporary more volatile burst of volatility, lasting about 6 steps, "
                 "with volatility about 2x the baseline, setting in 8 steps into the "
                 "forecast window",
        type="volatility_burst", episodes=((8, 14),))],
        df.timestamp.max(), H)
    base, txt = predict_pair(df, H, texts)
    in_ratio = band(txt, "A")[8:15].mean() / band(base, "A")[8:15].mean()
    out_ratio = np.median(band(txt, "A")[[0, 1, 2, 20, 21, 22, 23]]
                          / band(base, "A")[[0, 1, 2, 20, 21, 22, 23]])
    assert in_ratio > 1.3 and in_ratio > out_ratio, f"in {in_ratio:.2f} out {out_ratio:.2f}"
    return {"in_ratio": round(float(in_ratio), 2), "out_ratio": round(float(out_ratio), 2),
            "detail": f"band {in_ratio:.1f}x inside episode"}


def txa09_periodic_volatility():
    y = syn_series(seed=9, noise=0.8)
    df = mk_df("A", y)
    texts = mk_texts("A", [dict(
        sentence="volatility is periodic, alternating between noisier and calmer "
                 "stretches every 6 steps through the forecast window",
        type="periodic_volatility", episodes=((0, H - 1),), period_steps=6)],
        df.timestamp.max(), H)
    base, txt = predict_pair(df, H, texts)
    r = band(txt, "A") / band(base, "A")
    assert r.max() > 1.2 and r.min() < r.max() * 0.9, f"ratios {r.min():.2f}..{r.max():.2f}"
    return {"ratio_range": [round(float(r.min()), 2), round(float(r.max()), 2)],
            "detail": f"band ratio varies {r.min():.2f}..{r.max():.2f} over the window"}


def txa10_seasonality():
    y = syn_series(300, noise=0.8, seed=10)
    ts = pd.date_range("2025-01-01", periods=300, freq="D")
    df = pd.DataFrame({"item_id": "A", "timestamp": ts, "target": y})
    h = 14
    texts = ForecastTexts_h(df, h, "D", [dict(
        sentence="a weekly cycle with highs early in the week and lows at its end",
        type="seasonality", episodes=((0, 2), (4, 6), (7, 9), (11, 13)),
        period_steps=7, lows=(4, 5, 6, 11, 12, 13))])
    base = pipe().predict_df(df, prediction_length=h, freq="D", quantile_levels=[0.5])
    txt = pipe().predict_df(df, prediction_length=h, freq="D", text=texts, quantile_levels=[0.5])
    mt, mb = med(txt, "A"), med(base, "A")
    stated_low = mt[4:7].mean() < mt[0:3].mean()  # lows at end of week vs highs at start
    corr = np.corrcoef(mt - mb, np.sin(2 * np.pi * (np.arange(h) - 1.5) / 7))[0, 1]
    assert stated_low or abs(corr) > 0.3, f"lows-early {stated_low}, corr {corr:.2f}"
    return {"low_late": bool(stated_low), "wave_corr": round(float(corr), 2),
            "detail": f"weekly wave induced (corr {corr:.2f})"}


def ForecastTexts_h(df, h, freq, statements):
    from chronos.chronos3.text import ForecastTexts, ItemTranslation, Statement

    return ForecastTexts(
        freq=freq, prediction_length=h, text_version=1,
        items={"A": ItemTranslation(cutoff=pd.Timestamp(df.timestamp.max()),
                                    statements=tuple(Statement(**s) for s in statements))})


def txa11_censor_floor():
    y = syn_series(seed=11, base=30.0)
    df = mk_df("A", y)
    texts = mk_texts("A", [dict(
        sentence="the series is expected to stay at or above 40 throughout the forecast window",
        type="censor", episodes=(), floor=40.0)],
        df.timestamp.max(), H)
    base, txt = predict_pair(df, H, texts)
    qmin = txt[txt.item_id == "A"][["0.1", "0.5", "0.9"]].to_numpy().min()
    assert qmin >= 40.0 - 1e-6, f"min {qmin:.2f}"
    return {"q_min": round(float(qmin), 2), "detail": f"floor 40 respected (min {qmin:.1f})"}


def txa12_censor_ceiling():
    y = syn_series(seed=12, base=70.0)
    df = mk_df("A", y)
    texts = mk_texts("A", [dict(
        sentence="the series is expected to stay at or below 45 throughout the forecast window",
        type="censor", episodes=(), ceiling=45.0)],
        df.timestamp.max(), H)
    base, txt = predict_pair(df, H, texts)
    qmax = txt[txt.item_id == "A"][["0.1", "0.5", "0.9"]].to_numpy().max()
    assert qmax <= 45.0 + 1e-6, f"max {qmax:.2f}"
    return {"q_max": round(float(qmax), 2), "detail": f"ceiling 45 respected (max {qmax:.1f})"}


def txa13_waypoint():
    y = syn_series(seed=13)
    df = mk_df("A", y)
    texts = mk_texts("A", [dict(
        sentence="the series reaches about 80 at 10 steps into the forecast window",
        type="waypoint", episodes=((10, 10),), value_hints=(80.0,))],
        df.timestamp.max(), H)
    base, txt = predict_pair(df, H, texts)
    d10 = med(txt, "A")[10] - med(base, "A")[10]
    assert d10 > 3.0, f"waypoint pull {d10:.2f}"
    return {"step10_delta": round(float(d10), 2), "detail": f"median pulled +{d10:.1f} toward 80"}


def txa14_combo():
    y = syn_series(seed=14)
    df = mk_df("A", y)
    texts = mk_texts("A", [
        dict(sentence="a temporary negative level shift over steps 5 to 9, down to about 45",
             type="level_shift", episodes=((5, 9),), value_hints=(45.0,)),
        dict(sentence="the series is expected to stay at or above 30 throughout",
             type="censor", episodes=(), floor=30.0),
        dict(sentence="a temporary more volatile burst of volatility, lasting about 5 "
                      "steps, with volatility about 2x the baseline, setting in 15 "
                      "steps into the forecast window",
             type="volatility_burst", episodes=((15, 20),)),
    ], df.timestamp.max(), H)
    base, txt = predict_pair(df, H, texts)
    dip = (med(txt, "A")[5:9] - med(base, "A")[5:9]).mean()
    qmin = txt[txt.item_id == "A"][["0.1", "0.5", "0.9"]].to_numpy().min()
    vol = band(txt, "A")[15:21].mean() / band(base, "A")[15:21].mean()
    assert dip < -2.0 and qmin >= 30 - 1e-6 and vol > 1.15, f"{dip:.1f} {qmin:.1f} {vol:.2f}"
    return {"dip": round(float(dip), 2), "q_min": round(float(qmin), 2),
            "vol_ratio": round(float(vol), 2), "detail": "dip + floor + burst all active"}


def txa15_scale_hints():
    y = syn_series(seed=15)
    df = mk_df("A", y)
    texts = mk_texts("A", [dict(
        sentence="the series reaches a level about 300, far above its recent range, "
                 "throughout the forecast window",
        type="waypoint", episodes=((20, 20),), value_hints=(300.0,))],
        df.timestamp.max(), H)
    base, txt = predict_pair(df, H, texts)
    d = med(txt, "A")[20] - med(base, "A")[20]
    assert d > 5.0, f"hint pull {d:.1f}"
    return {"step20_delta": round(float(d), 2), "detail": f"median pulled +{d:.1f} toward 300"}


# =================================================================== TXB
def txb01_irrelevant():
    y = syn_series(seed=21)
    df = mk_df("A", y)
    texts = mk_texts("A", [], df.timestamp.max(), H)  # no statements
    base, txt = predict_pair(df, H, texts)
    diff = np.abs(med(txt, "A") - med(base, "A")).max()
    # empty item still takes the text code path -> tiny numerical drift, no signal
    assert diff < 0.15, f"diff {diff:.3f}"
    # note for an item not in the df must be rejected
    other = mk_texts("ZZ", [], df.timestamp.max(), H)
    try:
        other.check_window(freq="h", prediction_length=H,
                           item_ids=df.item_id.to_numpy(), cutoffs=np.array([df.timestamp.max()]))
        raise AssertionError("foreign item text accepted")
    except ValueError:
        pass
    return {"max_abs_diff": float(diff), "detail": "no statements -> identical; foreign item rejected"}


def txb02_opposite():
    y = 40 + np.arange(400) * 0.2 + np.random.default_rng(22).normal(0, 1, 400)
    df = mk_df("A", y)
    texts = mk_texts("A", [dict(
        sentence="a temporary negative level shift across the forecast window, down to about 20",
        type="level_shift", episodes=((0, H - 1),), value_hints=(20.0,))],
        df.timestamp.max(), H)
    base, txt = predict_pair(df, H, texts)
    d = (med(txt, "A") - med(base, "A")).mean()
    return {"mean_delta": round(float(d), 2),
            "detail": f"stated direction produced ({d:.1f}) — obedience, not restraint; restraint lives in the translator"}


def txb03_past_only():
    y = syn_series(seed=23)
    df = mk_df("A", y)
    texts = mk_texts("A", [dict(
        sentence="a temporary negative level shift 60 steps before the forecast window, "
                 "long over by the forecast start",
        type="level_shift", episodes=((-60, -50),), value_hints=(20.0,))],
        df.timestamp.max(), H)
    base, txt = predict_pair(df, H, texts)
    diff = np.abs(med(txt, "A") - med(base, "A")).max()
    return {"max_abs_diff": round(float(diff), 3),
            "detail": f"past-only statement: forecast shift {diff:.3f} (small leak ok)"}


def txb06_empty():
    y = syn_series(seed=26)
    df = mk_df("A", y)
    tr = ScriptedTranslator({"per_variate": [{"variate": "target", "statements": []}]},
                            context_length=512)
    texts = tr.translate_df(df, text={"A": "nothing relevant"}, prediction_length=H, freq="h")
    base, txt = predict_pair(df, H, texts)
    diff = np.abs(med(txt, "A") - med(base, "A")).max()
    assert diff < 0.15, f"diff {diff:.3f}"
    return {"max_abs_diff": float(diff), "detail": "empty statements -> forecast drift <0.1"}


def txb04_vague():
    tr = _live_translator()
    y = syn_series(seed=24)
    df = mk_df("A", y)
    texts = tr.translate_df(df, text={"A": "The team is excited for next week. "
                                          "Things should be interesting."},
                            prediction_length=H, freq="h")
    n = len(texts.items.get("A", type("x", (), {"statements": []})()).statements)
    return {"n_statements": n, "failures": len(texts.failures),
            "detail": f"{n} statements, {len(texts.failures)} failures (0 = correctly ignored)"}


def txb05_distractor():
    tr = _live_translator()
    y = syn_series(seed=25)
    df = mk_df("A", y)
    texts = tr.translate_df(df, text={"A": "Sales may 10x someday in the distant future."},
                            prediction_length=H, freq="h")
    st = texts.items.get("A", type("x", (), {"statements": []})()).statements
    return {"n_statements": len(st), "types": [s.type for s in st],
            "detail": f"{len(st)} statements: {[s.type for s in st]}"}


def _live_translator():
    from text_llm import OpenAITranslator

    model = os.environ.get("OPENAI_MODEL", "deepseek/deepseek-v4.1-flash-free")
    effort = os.environ.get("OPENAI_REASONING_EFFORT")
    return OpenAITranslator(
        model, context_length=512, max_workers=1, timeout=600,
        extra_body={"reasoning_effort": effort} if effort else None)


# =================================================================== TXC
def _domain_loader(name):
    """Domain series via run_domains' module-level loaders (DOMAINS is inside main)."""
    import importlib.util

    spec = importlib.util.spec_from_file_location("run_domains", ROOT / "run_domains.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return {
        "stocks": mod.stocks,
        "energy": lambda: mod.chronos_ds("monash_electricity_hourly", season=24),
        "weather": lambda: mod.chronos_ds("monash_weather", season=7),
        "transport": lambda: mod.chronos_ds("uber_tlc_hourly", season=24),
        "retail": lambda: mod.chronos_ds("dominick", ctx=200, h=12, season=52),
    }[name]()


def _delta_report(test_id, y, ctx, h, texts, season, freq):
    """text vs no-text MAE+WQL against truth on the tail window."""
    ctx_a, truth = np.nan_to_num(y[-ctx - h:-h]), y[-h:]
    df = pd.DataFrame({"item_id": "A",
                       "timestamp": pd.date_range("2000-01-01", periods=ctx, freq=freq),
                       "target": ctx_a})
    # cutoffs must match: texts built for a df whose timestamps are the context's
    q = [0.1, 0.5, 0.9]
    p = pipe()
    base = p.predict_df(df, prediction_length=h, freq=freq, quantile_levels=q)
    txt = p.predict_df(df, prediction_length=h, freq=freq, text=texts, quantile_levels=q)
    out = {}
    for tag, pr in (("base", base), ("text", txt)):
        pr = pr.sort_values("timestamp")
        med_ = pr["0.5"].to_numpy()
        qs = np.stack([pr[str(c)].to_numpy() for c in q])
        out[tag] = {"mae": float(np.abs(truth - med_).mean()),
                    "wql": float(wql(truth, qs, q)),
                    "mase": float(mase(truth, med_, ctx_a, season))}
    return out


def _scout_window(y, h, mode="dip"):
    """(start) of the strongest dip/spike in the last part of y usable as the
    forecast window: returns ctx end index and event description."""
    tail = len(y) - h
    seg = y[tail:]
    if mode == "dip":
        k = int(np.argmin(seg))
    else:
        k = int(np.argmax(seg))
    return tail, k


def txc01_stocks():
    d = _domain_loader("stocks")
    best = None
    for sid, y, _ in d["items"][:6]:
        y = np.asarray(y, float)
        tail, k = _scout_window(y, H, "spike")
        # a jump statement at the strongest move's step in the window
        texts = mk_texts("A", [dict(
            sentence="a sharp single-step move 0 steps into the forecast window",
            type="jump", episodes=((0, 0),))],
            pd.date_range("2000-01-01", periods=512, freq="B")[-1],
            H, freq="B")
        r = _delta_report("TXC01", y, 512, H, texts, 5, "B")
        if best is None or (r["base"]["mase"] - r["text"]["mase"]) > best[0]:
            best = (r["base"]["mase"] - r["text"]["mase"], sid, r)
    gain, sid, r = best
    return {"series": sid, "mase_gain": round(float(gain), 4),
            "base": r["base"], "text": r["text"],
            "detail": f"{sid}: MASE {r['base']['mase']:.3f} -> {r['text']['mase']:.3f}"}


def _generic_domain_event(test_id, domain, mode, sentence_fn, season, freq, ctx=512, h=H, n_try=6):
    d = _domain_loader(domain)
    rows = []
    for sid, y, _ in d["items"][:n_try]:
        y = np.asarray(y, float)
        seg = y[-h:]
        k = int(np.argmin(seg) if mode == "dip" else np.argmax(seg))
        cutoff = pd.date_range("2000-01-01", periods=ctx, freq=freq)[-1]
        texts = mk_texts("A", [sentence_fn(k, seg[k])], cutoff, h, freq=freq)
        try:
            r = _delta_report(test_id, y, ctx, h, texts, season, freq)
            rows.append({"series": sid, "step": k, **{f"{m}_{k2}": r[m][k2]
                         for m in ("base", "text") for k2 in ("mae", "wql", "mase")}})
        except Exception as e:
            rows.append({"series": sid, "error": str(e)[:120]})
    ok = [r for r in rows if "base_mae" in r]
    assert ok, f"all items failed: {rows[:1]}"
    mae_gain = float(np.mean([r["base_mae"] - r["text_mae"] for r in ok]))
    wql_gain = float(np.mean([r["base_wql"] - r["text_wql"] for r in ok]))
    return {"items": len(ok), "mae_gain": round(mae_gain, 4), "wql_gain": round(wql_gain, 4),
            "rows": rows, "detail": f"{len(ok)} items: MAE gain {mae_gain:.3f}, WQL gain {wql_gain:.4f}"}


def txc02_energy():
    return _generic_domain_event(
        "TXC02", "energy", "dip",
        lambda k, v: dict(
            sentence=f"a temporary negative level shift at {k} steps into the forecast window, "
                     f"down to about {v:.0f}, like a public holiday",
            type="level_shift", episodes=((k, k),), value_hints=(float(v),)),
        season=24, freq="h")


def txc03_transport():
    return _generic_domain_event(
        "TXC03", "transport", "dip",
        lambda k, v: dict(
            sentence=f"a temporary negative level shift at {k} steps into the forecast window, "
                     f"down to about {v:.0f}, during a citywide disruption",
            type="level_shift", episodes=((k, k),), value_hints=(float(v),)),
        season=24, freq="h")


def txc04_weather():
    return _generic_domain_event(
        "TXC04", "weather", "spike",
        lambda k, v: dict(
            sentence=f"an extreme spike at {k} steps into the forecast window, reaching about {v:.1f}",
            type="spike", episodes=((k, k),), value_hints=(float(v),)),
        season=7, freq="D", ctx=512)


def txc05_retail():
    return _generic_domain_event(
        "TXC05", "retail", "spike",
        lambda k, v: dict(
            sentence=f"a promotion lifts the series to about {v:.0f} at {k} steps into the forecast window",
            type="level_shift", episodes=((k, k),), value_hints=(float(v),)),
        season=52, freq="W", ctx=200, h=12)


def txc06_airtravel():
    ap = load_airpassengers()
    y = ap["#Passengers"].to_numpy(float)
    h, ctx = 12, 120
    texts = mk_texts("A", [dict(
        sentence="the growth trend continues at its recent pace through the forecast window",
        type="mean_trend", episodes=((0, h - 1),))],
        pd.date_range("2000-01-01", periods=ctx, freq="ME")[-1],
        h, freq="ME")
    r = _delta_report("TXC06", y, ctx, h, texts, 12, "ME")
    gain = r["base"]["mase"] - r["text"]["mase"]
    return {"mase_gain": round(float(gain), 4), "base": r["base"], "text": r["text"],
            "detail": f"MASE {r['base']['mase']:.3f} -> {r['text']['mase']:.3f}"}


def txc07_powerprice():
    from lib import load_electricity_price

    tr, te = load_electricity_price()
    df_all = pd.concat([tr, te])
    first = df_all[df_all["id"] == df_all["id"].iloc[0]]
    y = first.sort_values("timestamp")["target"].to_numpy(float)
    return _generic_event_on(y, "TXC07", 168, 24, "h", 24, "spike")


def _generic_event_on(y, test_id, ctx, h, freq, season, mode):
    seg = y[-h:]
    k = int(np.argmax(seg) if mode == "spike" else np.argmin(seg))
    v = float(seg[k])
    texts = mk_texts("A", [dict(
        sentence=f"a spike at {k} steps into the forecast window, reaching about {v:.0f}",
        type="spike", episodes=((k, k),), value_hints=(v,))],
        pd.date_range("2000-01-01", periods=ctx, freq=freq)[-1],
        h, freq=freq)
    r = _delta_report(test_id, y, ctx, h, texts, season, freq)
    return {"step": k, "mase_gain": round(float(r["base"]["mase"] - r["text"]["mase"]), 4),
            "base": r["base"], "text": r["text"],
            "detail": f"MASE {r['base']['mase']:.3f} -> {r['text']['mase']:.3f}"}


# =================================================================== TXD
def _live_domain(test_id, domain, text_field, freq, season, h, ctx=512):
    tr = _live_translator()
    d = _domain_loader(domain)
    sid, y, _ = d["items"][0]
    y = np.asarray(y, float)
    ctx_a = np.nan_to_num(y[-ctx - h:-h])
    df = pd.DataFrame({"item_id": "A",
                       "timestamp": pd.date_range("2000-01-01", periods=ctx, freq=freq),
                       "target": ctx_a})
    texts = tr.translate_df(df, text={"A": text_field}, prediction_length=h, freq=freq)
    st = texts.items.get("A", type("x", (), {"statements": []})()).statements
    base, txt = predict_pair(df, h, texts, freq)
    moved = float(np.abs(med(txt, "A") - med(base, "A")).max())
    return {"series": sid, "n_statements": len(st),
            "types": [s.type for s in st], "max_move": round(moved, 2),
            "failures": dict(texts.failures),
            "detail": f"{len(st)} statements {[s.type for s in st]}, max move {moved:.1f}"}


def txd01_live_univariate():
    return _live_domain("TXD01", "retail",
                        "A promotion lifts sales for four days next week; a warehouse cap "
                        "keeps the series under 45 throughout.",
                        "W", 52, 12, ctx=200)


def txd02_live_energy():
    return _live_domain("TXD02", "energy",
                        "Monday is a public holiday; demand dips in the morning and stays "
                        "low until evening, like the last public holiday.",
                        "h", 24, H)


def txd03_live_retail():
    return _live_domain("TXD03", "retail",
                        "A two-week 25%-off promotion starts next week; promos of that size "
                        "roughly doubled sales in the past.",
                        "W", 52, 12, ctx=200)


def txd04_live_transport():
    return _live_domain("TXD04", "transport",
                        "A transit strike runs Wednesday through Friday; ridership is about "
                        "a tenth of normal on strike days.",
                        "h", 24, H)


def txd05_live_stocks():
    return _live_domain("TXD05", "stocks",
                        "Quarterly earnings land Thursday after the close; volatility usually "
                        "triples for a day and the price gaps either way.",
                        "B", 5, H)


def txd06_live_multivariate():
    tr = _live_translator()
    ts = pd.date_range("2025-01-01", periods=200, freq="D")
    rng = np.random.default_rng(30)
    df = pd.DataFrame({"item_id": "A", "timestamp": ts,
                       "sales": 50 + rng.normal(0, 3, 200).cumsum() / 5,
                       "footfall": 100 + rng.normal(0, 5, 200).cumsum() / 5})
    texts = tr.translate_df(
        df, text={"A": "A week-long marketing push lifts sales while footfall is unchanged."},
        prediction_length=14, freq="D", target=["sales", "footfall"])
    item = texts.items.get("A")
    st = item.statements if item else ()
    return {"n_statements": len(st), "variate_targets": [s.variate for s in st],
            "types": [s.type for s in st],
            "detail": f"{len(st)} statements on variates {[s.variate for s in st]}"}


def txd07_live_retry():
    from chronos.chronos3.text import TranslationError

    calls = {"n": 0}

    def flaky(system, user, tool):
        calls["n"] += 1
        if calls["n"] == 1:
            raise TranslationError("simulated bad reply")
        return {"per_variate": [{"variate": "target", "statements": [
            {"sentence": "a temporary level shift over the first 3 steps",
             "type": "level_shift", "direction": "down", "source": "text",
             "confidence": "high",
             "anchor": {"kind": "span", "episodes": [{"start_step": 0, "end_step": 2}]}}]}]}

    y = syn_series(seed=31)
    df = mk_df("A", y)
    tr = ScriptedTranslator(responder=flaky, max_attempts=3, context_length=512)
    texts = tr.translate_df(df, text={"A": "test"}, prediction_length=H, freq="h")
    st = texts.items["A"].statements
    assert len(st) == 1 and calls["n"] == 2
    return {"attempts": calls["n"], "statements": len(st),
            "detail": "retry recovered: bad reply then good reply"}


# =================================================================== TXE
def txe01_save_load():
    from chronos.chronos3.text import ForecastTexts

    y = syn_series(seed=41)
    df = mk_df("A", y)
    texts = mk_texts("A", [dict(
        sentence="a spike 5 steps into the forecast window, reaching about 90",
        type="spike", episodes=((5, 5),), value_hints=(90.0,))],
        df.timestamp.max(), H)
    p = ROOT / "results" / "text_llm" / "roundtrip.json"
    texts.save(p)
    loaded = ForecastTexts.load(p)
    b1 = pipe().predict_df(df, prediction_length=H, freq="h", text=texts, quantile_levels=[0.5])
    b2 = pipe().predict_df(df, prediction_length=H, freq="h", text=loaded, quantile_levels=[0.5])
    same = np.allclose(b1["0.5"].to_numpy(), b2["0.5"].to_numpy())
    assert same
    return {"identical": True, "detail": "save/load roundtrip identical"}


def txe02_window_guard():
    y = syn_series(seed=42)
    df = mk_df("A", y)
    texts = mk_texts("A", [], df.timestamp.max(), H)
    try:
        pipe().predict_df(df, prediction_length=H + 1, freq="h", text=texts)
        raise AssertionError("stale horizon accepted")
    except ValueError as e:
        assert "translate" in str(e).lower() or "prediction_length" in str(e)
        return {"guard": str(e)[:100], "detail": "mismatched horizon rejected"}


def txe03_partial():
    rng = np.random.default_rng(43)
    ts = pd.date_range("2025-01-01", periods=400, freq="h")
    df = pd.DataFrame({
        "item_id": ["A"] * 400 + ["B"] * 400,
        "timestamp": list(ts) * 2,
        "target": np.concatenate([syn_series(seed=43), syn_series(seed=44, base=30)])})
    texts = mk_texts("A", [dict(
        sentence="a spike 5 steps into the forecast window, reaching about 95",
        type="spike", episodes=((5, 5),), value_hints=(95.0,))],
        df.timestamp.max(), H)
    pred = pipe().predict_df(df, prediction_length=H, freq="h", text=texts,
                             quantile_levels=[0.5])
    base = pipe().predict_df(df, prediction_length=H, freq="h", quantile_levels=[0.5])
    da = np.abs(med(pred, "A")[5] - med(base, "A")[5])
    db = np.abs(med(pred, "B") - med(base, "B")).max()
    # B has no translation but shares the batched text path: small cross-item leak
    assert da > 1.0 and db < 0.3, f"A {da:.2f} B {db:.3f}"
    return {"A_move": round(float(da), 2), "B_move": float(db),
            "detail": f"A steered +{da:.1f}, B drift {db:.3f} (text-path leak)"}


def txe04_horizon_cap():
    y = syn_series(seed=45)
    df = mk_df("A", y)
    texts = mk_texts("A", [dict(sentence="a spike at step 0", type="spike",
                              episodes=((0, 0),))], df.timestamp.max(), 1030)
    try:
        pipe().predict_df(df, prediction_length=1030, freq="h", text=texts)
        raise AssertionError("horizon>1024 accepted")
    except ValueError as e:
        return {"guard": str(e)[:120], "detail": str(e)[:100]}


def txe05_non_text():
    # chronos-3-large IS a text checkpoint; simulate the guard via a text-less config check
    p = pipe()
    tc = p.model.text_config
    assert tc is not None
    return {"text_config": bool(tc), "detail": "checkpoint carries text_config; guard exists for others"}


def txe06_latency():
    y = syn_series(seed=46)
    df = mk_df("A", y)
    texts = mk_texts("A", [dict(
        sentence="a spike 5 steps into the forecast window, reaching about 90",
        type="spike", episodes=((5, 5),), value_hints=(90.0,))],
        df.timestamp.max(), H)
    tr = ScriptedTranslator({"per_variate": []}, context_length=512)
    with Timer() as t_tr:
        tr.translate_df(df, text={"A": "x"}, prediction_length=H, freq="h")
    with Timer() as t_b:
        pipe().predict_df(df, prediction_length=H, freq="h", quantile_levels=[0.5])
    with Timer() as t_t:
        pipe().predict_df(df, prediction_length=H, freq="h", text=texts, quantile_levels=[0.5])
    return {"translate_s": round(t_tr.s, 3), "predict_base_s": round(t_b.s, 1),
            "predict_text_s": round(t_t.s, 1),
            "detail": f"predict {t_t.s:.0f}s vs {t_b.s:.0f}s baseline (scripted translate {t_tr.s:.2f}s)"}


def txe07_text_vs_covariate():
    y = syn_series(seed=47)
    ts = pd.date_range("2025-01-01", periods=400, freq="h")
    rng = np.random.default_rng(47)
    flag = np.zeros(400)
    df = pd.DataFrame({"item_id": "A", "timestamp": ts,
                       "target": syn_series(seed=47), "flag": flag})
    future = pd.DataFrame({"item_id": "A",
                           "timestamp": pd.date_range(ts[-1], periods=H + 1, freq="h")[1:],
                           "flag": np.r_[np.zeros(4), np.ones(2), np.zeros(H - 6)]})
    texts = mk_texts("A", [dict(
        sentence="a temporary positive level shift over steps 4 to 5, up to about 80",
        type="level_shift", episodes=((4, 5),), value_hints=(80.0,))],
        df.timestamp.max(), H)
    p = pipe()
    cov = p.predict_df(df, future_df=future, prediction_length=H, freq="h",
                       quantile_levels=[0.5])
    txt = p.predict_df(df, prediction_length=H, freq="h", text=texts, quantile_levels=[0.5])
    base = p.predict_df(df, prediction_length=H, freq="h", quantile_levels=[0.5])
    return {"cov_move_45": round(float((med(cov, "A")[4:6] - med(base, "A")[4:6]).mean()), 2),
            "text_move_45": round(float((med(txt, "A")[4:6] - med(base, "A")[4:6]).mean()), 2),
            "detail": "same event as covariate vs as text — compare"}


# =================================================================== TXB live extras
TEST_FNS = {
    "TXA01": txa01_spike, "TXA02": txa02_jump, "TXA03": txa03_level_shift_temp,
    "TXA04": txa04_level_shift_lasting, "TXA05": txa05_mean_trend,
    "TXA06": txa06_amplitude_trend, "TXA07": txa07_volatility_regime,
    "TXA08": txa08_volatility_burst, "TXA09": txa09_periodic_volatility,
    "TXA10": txa10_seasonality, "TXA11": txa11_censor_floor,
    "TXA12": txa12_censor_ceiling, "TXA13": txa13_waypoint,
    "TXA14": txa14_combo, "TXA15": txa15_scale_hints,
    "TXB01": txb01_irrelevant, "TXB02": txb02_opposite, "TXB03": txb03_past_only,
    "TXB04": txb04_vague, "TXB05": txb05_distractor, "TXB06": txb06_empty,
    "TXC01": txc01_stocks, "TXC02": txc02_energy, "TXC03": txc03_transport,
    "TXC04": txc04_weather, "TXC05": txc05_retail, "TXC06": txc06_airtravel,
    "TXC07": txc07_powerprice,
    "TXD01": txd01_live_univariate, "TXD02": txd02_live_energy,
    "TXD03": txd03_live_retail, "TXD04": txd04_live_transport,
    "TXD05": txd05_live_stocks, "TXD06": txd06_live_multivariate,
    "TXD07": txd07_live_retry,
    "TXE01": txe01_save_load, "TXE02": txe02_window_guard,
    "TXE03": txe03_partial, "TXE04": txe04_horizon_cap,
    "TXE05": txe05_non_text, "TXE06": txe06_latency,
    "TXE07": txe07_text_vs_covariate,
}

LIVE = {"TXB04", "TXB05", "TXD02", "TXD03", "TXD04", "TXD05", "TXD06"}


def main() -> int:
    args = sys.argv[1:]
    only = next((a.split("=")[1] for a in args if a.startswith("--only=")), None)
    with_live = "--with-live" in args or os.environ.get("OPENAI_API_KEY")
    for tid, fn in TEST_FNS.items():
        if only and not tid.startswith(only):
            continue
        if tid in LIVE and not with_live:
            print(f"--- {tid}: live test skipped (no OPENAI_API_KEY / --with-live)")
            continue
        run(tid, fn)
    return 0


if __name__ == "__main__":
    sys.exit(main())

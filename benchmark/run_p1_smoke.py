"""P1_smoke — F01_load (both models) + F02_univariate (end-to-end tiny forecast).

Run:  .venv/bin/python benchmark/run_p1_smoke.py
Downloads weights on first run (~837MB + ~3GB to ~/.cache/huggingface).
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from lib import (Timer, gen_syn_trend_seasonal, load_airpassengers, rss_mb,
                 save_metrics)
from tracker import ProgressTracker

TRACKER = ProgressTracker(Path(__file__).parent / "progress.json")
CTX, H = 512, 96  # smoke-sized: small context so chronos-3-large CPU runs fast


def hf_cache_mb() -> float:
    d = Path.home() / ".cache" / "huggingface"
    if not d.exists():
        return 0.0
    return sum(f.stat().st_size for f in d.rglob("*") if f.is_file()) / 1e6


def f01_load_timestral():
    from timestral import TimestralForecaster

    before = hf_cache_mb()
    rss0 = rss_mb()
    with Timer() as t:
        m = TimestralForecaster.from_pretrained("mistralai/Timestral-209M", device="cpu")
    metrics = {
        "load_s": round(t.s, 2), "download_mb_delta": round(hf_cache_mb() - before, 1),
        "rss_after_load_mb": round(rss_mb(), 1), "rss_load_delta_mb": round(rss_mb() - rss0, 1),
        "device": str(m.device),
    }
    path = save_metrics("F01_load", "timestral_209m", metrics)
    return m, metrics, path


def f01_load_chronos():
    from chronos import Chronos3Pipeline

    before = hf_cache_mb()
    rss0 = rss_mb()
    with Timer() as t:
        p = Chronos3Pipeline.from_pretrained("amazon/chronos-3-large", device_map="cpu")
    metrics = {
        "load_s": round(t.s, 2), "download_mb_delta": round(hf_cache_mb() - before, 1),
        "rss_after_load_mb": round(rss_mb(), 1), "rss_load_delta_mb": round(rss_mb() - rss0, 1),
        "device": str(p.model.device), "dtype": str(p.model.dtype),
    }
    path = save_metrics("F01_load", "chronos3_large", metrics)
    return p, metrics, path


def f02_timestral(m):
    ds = gen_syn_trend_seasonal()
    ctx = ds["target"][-CTX:]
    with Timer() as t:
        fc = m.forecast(ctx, prediction_length=H)
    ok = fc.quantiles.shape == (1, 1, H, 21) and np.isfinite(fc.median).all()
    ap = load_airpassengers()
    ctx2 = ap["#Passengers"].to_numpy(float)
    with Timer() as t2:
        fc2 = m.forecast(ctx2, prediction_length=24)
    metrics = {
        "syn_shape_ok": bool(ok), "syn_shape": list(fc.quantiles.shape),
        "syn_latency_s": round(t.s, 3), "syn_median_head": fc.median.ravel()[:4].tolist(),
        "air_shape": list(fc2.quantiles.shape), "air_latency_s": round(t2.s, 3),
        "air_median_head": fc2.median.ravel()[:4].tolist(),
    }
    return save_metrics("F02_univariate", "timestral_209m", metrics)


def f02_chronos(p):
    ds = gen_syn_trend_seasonal()
    ctx = ds["target"][-CTX:][None, None]  # (1,1,T) 3-d required
    with Timer() as t:
        preds = p.predict(ctx, prediction_length=H, batch_size=8,
                          context_upsampling=False, cross_learning=False)
    out = preds[0]
    ok = tuple(out.shape) == (1, 103, H) and np.isfinite(out.numpy()).all()
    ap = load_airpassengers()
    ctx2 = ap["#Passengers"].to_numpy(float)[None, None]
    with Timer() as t2:
        preds2 = p.predict(ctx2, prediction_length=24,
                           batch_size=8, context_upsampling=False, cross_learning=False)
    metrics = {
        "syn_shape_ok": bool(ok), "syn_shape": list(out.shape),
        "syn_latency_s": round(t.s, 3),
        "syn_median_head": out[0, p.quantiles.index(0.5), :4].tolist(),
        "air_shape": list(preds2[0].shape), "air_latency_s": round(t2.s, 3),
    }
    return save_metrics("F02_univariate", "chronos3_large", metrics)


def main():
    TRACKER.set_phase("P1_smoke")

    with TRACKER.test("F01_load", "timestral_209m") as run:
        tm, m1, path = f01_load_timestral()
        run["metrics_file"] = path
    print("timestral load:", m1)

    with TRACKER.test("F02_univariate", "timestral_209m") as run:
        path = f02_timestral(tm)
        run["metrics_file"] = path
    print("timestral F02 done")

    with TRACKER.test("F01_load", "chronos3_large") as run:
        cm, m2, path = f01_load_chronos()
        run["metrics_file"] = path
    print("chronos load:", m2)

    with TRACKER.test("F02_univariate", "chronos3_large") as run:
        path = f02_chronos(cm)
        run["metrics_file"] = path
    print("chronos F02 done")

    print(TRACKER.summary())


if __name__ == "__main__":
    main()

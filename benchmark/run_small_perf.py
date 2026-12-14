"""SML04: memory footprint + throughput for the small-model suite.

Measures RSS delta across model load (weights resident) and series/sec on a
512-step univariate forecast. Run per venv:
  .venv/bin/python benchmark/run_small_perf.py timestral_5m chronos3_tiny
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import psutil

sys.path.insert(0, str(Path(__file__).parent))
import importlib.util

_spec = importlib.util.spec_from_file_location("run_small", Path(__file__).parent / "run_small.py")
sm = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(sm)
from lib import save_metrics  # noqa: E402


def rss_mb():
    return psutil.Process().memory_info().rss / 1e6


def run_model(name):
    loader, fcast = sm.MODELS[name]
    rss0 = rss_mb()
    t0 = time.time()
    m = loader()
    load_s = time.time() - t0
    rss_load = rss_mb() - rss0
    ctx = np.random.default_rng(0).normal(0, 1, sm.CTX).cumsum() + 100
    q, levels = fcast(m, ctx, sm.H)  # warm
    rss_warm = rss_mb() - rss0
    n, t0 = 0, time.time()
    while time.time() - t0 < 5:
        fcast(m, ctx, sm.H); n += 1
    sps = n / (time.time() - t0)
    res = {"model": name, "load_s": round(load_s, 1),
           "rss_mb_loaded": round(rss_load), "rss_mb_working": round(rss_warm),
           "forecast_s_per_item": round(1 / sps, 4), "series_per_s": round(sps, 1),
           "protocol": "512 ctx, h=24, 5s timed loop, CPU"}
    save_metrics("SML04_rss_throughput", name, res)
    print(name, res)


if __name__ == "__main__":
    for name in sys.argv[1:]:
        try:
            run_model(name)
        except Exception as e:
            print(f"{name}: FAILED — {type(e).__name__}: {e}")

"""SML02 rolling-origin backtest for the small-model suite — 3 consecutive
origins per item, same protocol as run_p4_backtests.R01:

    end = len(y) - k*h for k in 0..2
    ctx  = y[max(0, end-ctx-h) : end-h]   truth = y[end-h : end]

Same adapters as run_small.py; reads results/domains_cache.npz.
Run per venv, e.g.:
  .venv/bin/python benchmark/run_small_backtest.py timestral_5m chronos3_tiny
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import importlib.util

_spec = importlib.util.spec_from_file_location("run_small", Path(__file__).parent / "run_small.py")
sm = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(sm)
from lib import mase, save_metrics  # noqa: E402

ORIGINS = 3
CTX, H = sm.CTX, sm.H


def run_model(name):
    loader, fcast = sm.MODELS[name]
    m = loader()
    domains = sm.load_domains()
    res = {}
    for dom, d in domains.items():
        h = 12 if dom == "retail" else H
        win = 200 if dom == "retail" else CTX
        need_ctx = max(win, CTX)
        per = []
        n_fail = 0
        for y in d["items"]:
            for k in range(ORIGINS):
                end = len(y) - k * h
                ctx_a = y[max(0, end - win - h):end - h]
                truth = y[end - h:end]
                if len(ctx_a) < win // 2 or len(truth) < h:
                    continue
                if len(ctx_a) < need_ctx:
                    ctx_a = np.pad(ctx_a, (need_ctx - len(ctx_a), 0),
                                   constant_values=ctx_a[0])
                ok = ~np.isnan(truth)
                try:
                    q, levels = fcast(m, np.nan_to_num(ctx_a.astype(np.float64)), h)
                    q = np.asarray(q)
                    med = q[int(np.argmin(np.abs(np.array(levels) - 0.5)))][ok]
                    per.append(mase(truth[ok], med, np.nan_to_num(ctx_a), d["season"]))
                except Exception:
                    n_fail += 1
        per = np.asarray(per)
        res[dom] = {"n_eval": int(per.size), "n_fail": n_fail,
                    "mase": round(float(np.nanmean(per)), 4),
                    "mase_med": round(float(np.nanmedian(per)), 4),
                    "p90": round(float(np.nanpercentile(per, 90)), 4)} if per.size else {"n_eval": 0}
    res["meta"] = {"model": name, "origins": ORIGINS, "protocol": "R01-identical (3 consecutive h-windows/item)"}
    save_metrics("SML02_rolling_backtest", name, res)
    print(f"{name}: " + "; ".join(f"{d_} mase={v['mase']}" for d_, v in res.items() if d_ != "meta"))


if __name__ == "__main__":
    for name in sys.argv[1:]:
        try:
            run_model(name)
        except Exception as e:
            print(f"{name}: FAILED — {type(e).__name__}: {e}")

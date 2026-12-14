"""P3_perf — sweeps, latency, long horizon, compile (plan.json F08-F10, F22, F24).

CPU-only host: chronos-3-large caps at ctx 16384 / batch 32. All latency numbers
must be reported as CPU-only.

Run:  .venv/bin/python benchmark/run_p3_perf.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
from lib import Timer, get_dataset, mase, rss_mb, save_metrics, wql
from tracker import ProgressTracker

TRACKER = ProgressTracker(Path(__file__).parent / "progress.json")
H = 96


def run_timestral(m):
    def rec(tid, fn):
        with TRACKER.test(tid, "timestral_209m") as run:
            run["metrics_file"] = save_metrics(tid, "timestral_209m", fn())
        print(f"  T {tid}: ok")

    def fore(ctx, h=H):
        return m.forecast(ctx, prediction_length=h, symmetric_averaging=False)

    # F08 context sweep ------------------------------------------------------------
    def f08():
        d = get_dataset("syn_trend_seasonal")
        y = np.tile(d["target"], 21)  # 63000 pts
        out = {}
        for c in (256, 1024, 4096, 16384, 32768):
            ctx, truth = y[-c - H:-H], y[-H:]
            with Timer() as t:
                fc = fore(ctx)
            out[str(c)] = {"lat_s": round(t.s, 2), "mase": mase(truth, fc.median.ravel(), ctx, 24),
                           "wql": wql(truth, fc.quantiles.numpy()[0, 0].T, m.quantile_levels)}
        return out
    rec("F08_context_sweep", f08)

    # F09 horizon in-pass -------------------------------------------------------------
    def f09():
        d = get_dataset("syn_trend_seasonal")
        y = np.tile(d["target"], 8)
        out = {}
        for h in (24, 96, 192, 512, 1024):
            ctx, truth = y[-1024 - h:-h], y[-h:]
            with Timer() as t:
                fc = fore(ctx, h)
            out[str(h)] = {"lat_s": round(t.s, 2), "mase": mase(truth, fc.median.ravel(), ctx, 24)}
        return out
    rec("F09_horizon_inpass", f09)

    # F10 long horizon 2048 -----------------------------------------------------------
    def f10():
        d = get_dataset("syn_trend_seasonal")
        y = np.tile(d["target"], 10)
        ctx, truth = y[-2048 - 2048:-2048], y[-2048:]
        with Timer() as t:
            try:
                fc = fore(ctx, 2048)
                return {"supported": True, "lat_s": round(t.s, 2), "shape": list(fc.quantiles.shape),
                        "mase": mase(truth, fc.median.ravel(), ctx, 24)}
            except Exception as e:  # noqa: BLE001
                return {"supported": False, "error": f"{type(e).__name__}: {str(e)[:150]}"}
    rec("F10_horizon_long", f10)

    # F22 batch sweep ------------------------------------------------------------------
    def f22():
        d = get_dataset("syn_trend_seasonal")
        ctx = d["target"][-1024:]
        out = {}
        for b in (1, 4, 16, 64):
            x = np.tile(ctx, (b, 1))
            with Timer() as t:
                fore(x)
            out[str(b)] = {"lat_s": round(t.s, 2), "series_per_s": round(b / t.s, 2)}
        return out
    rec("F22_batch_sweep", f22)

    # F24 compile (n/a for timestral — mark skipped) --------------------------------------
    rec("F24_compile", lambda: {"skipped": "timestral has no compile flag"})


def run_chronos(p):
    def rec(tid, fn):
        with TRACKER.test(tid, "chronos3_large") as run:
            run["metrics_file"] = save_metrics(tid, "chronos3_large", fn())
        print(f"  C {tid}: ok")

    def pred(ctx, h=H, bs=32, **kw):
        kw = {"cross_learning": False, "context_upsampling": False,
              "symmetric_averaging": False, **kw}
        x = np.asarray(ctx, dtype=np.float32)
        if x.ndim == 1:
            x = x[None, None]
        elif x.ndim == 2:
            x = x[None]
        return p.predict(x, prediction_length=h, batch_size=bs, **kw)

    def f08():
        d = get_dataset("syn_trend_seasonal")
        y = np.tile(d["target"], 21)
        out = {}
        for c in (256, 1024, 4096, 16384):  # 32768 skipped on CPU (see plan tiering)
            ctx, truth = y[-c - H:-H], y[-H:]
            with Timer() as t:
                pr = pred(ctx)
            med = pr[0][0, p.quantiles.index(0.5)].numpy()
            out[str(c)] = {"lat_s": round(t.s, 2), "mase": mase(truth, med, ctx, 24),
                           "wql": wql(truth, pr[0][0].numpy(), p.quantiles)}
        out["32768"] = {"skipped": "too slow on CPU fp32"}
        return out
    rec("F08_context_sweep", f08)

    def f09():
        d = get_dataset("syn_trend_seasonal")
        y = np.tile(d["target"], 8)
        out = {}
        for h in (24, 96, 192, 512, 1024):
            ctx, truth = y[-1024 - h:-h], y[-h:]
            with Timer() as t:
                pr = pred(ctx, h)
            med = pr[0][0, p.quantiles.index(0.5)].numpy()
            out[str(h)] = {"lat_s": round(t.s, 2), "mase": mase(truth, med, ctx, 24)}
        return out
    rec("F09_horizon_inpass", f09)

    def f10():
        d = get_dataset("syn_trend_seasonal")
        y = np.tile(d["target"], 10)
        ctx, truth = y[-2048 - 2048:-2048], y[-2048:]
        with Timer() as t:
            try:
                pr = pred(ctx, 2048)
                med = pr[0][0, p.quantiles.index(0.5)].numpy()
                return {"supported": True, "lat_s": round(t.s, 2), "shape": list(pr[0][0].shape),
                        "mase": mase(truth, med, ctx, 24)}
            except Exception as e:  # noqa: BLE001
                return {"supported": False, "error": f"{type(e).__name__}: {str(e)[:150]}"}
    rec("F10_horizon_long", f10)

    def f22():
        d = get_dataset("syn_trend_seasonal")
        ctx = d["target"][-1024:]
        out = {}
        for b in (1, 4, 16, 32):
            x = np.tile(ctx, (b, 1))[:, None]
            with Timer() as t:
                pred(x)
            out[str(b)] = {"lat_s": round(t.s, 2), "series_per_s": round(b / t.s, 2)}
        out["64"] = {"skipped": "fp32 CPU memory"}
        return out
    rec("F22_batch_sweep", f22)

    def f24():
        d = get_dataset("syn_trend_seasonal")
        ctx = d["target"][-1024:]
        with Timer() as t0:
            base = pred(ctx)
        try:
            import torch
            p.model.inner_forecast = torch.compile(p.model.inner_forecast)
            with Timer() as tw:  # warmup = compile time
                pred(ctx)
            with Timer() as t1:
                comp = pred(ctx)
            return {"compiled": True, "base_s": round(t0.s, 2),
                    "compile_warmup_s": round(tw.s, 2), "compiled_s": round(t1.s, 2)}
        except Exception as e:  # noqa: BLE001
            return {"compiled": False, "error": f"{type(e).__name__}: {str(e)[:150]}"}
    rec("F24_compile", f24)


def main():
    TRACKER.set_phase("P3_perf")
    from timestral import TimestralForecaster
    from chronos import Chronos3Pipeline

    print("timestral...")
    run_timestral(TimestralForecaster.from_pretrained("mistralai/Timestral-209M", device="cpu"))
    torch.cuda.empty_cache() if torch.cuda.is_available() else None

    print("chronos-3-large...")
    run_chronos(Chronos3Pipeline.from_pretrained("amazon/chronos-3-large", device_map="cpu"))
    print(TRACKER.summary())


if __name__ == "__main__":
    main()

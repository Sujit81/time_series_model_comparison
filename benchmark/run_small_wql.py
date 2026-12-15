"""SML22 — WQL (tail-weighted interval score) for the small wave.

The flagship suite reported WQL; the small board only carried MASE+PICP.
Same last-window protocol as run_small.py (ctx=512/h=24, retail 200/12),
capturing mean + median WQL per domain — medians are the honest headline
on sparse domains (mean WQL explodes on near-zero targets).

Run per venv (same model lists as run_small.py). DOM_CACHE env var selects
the item set (default domains_cache.npz).

Evidence: benchmark/results/small_wql/<model>/metrics.json
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import importlib.util

_spec = importlib.util.spec_from_file_location("run_small", Path(__file__).parent / "run_small.py")
sm = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(sm)
from lib import wql, save_metrics  # noqa: E402


def run_model(name):
    loader, fcast = sm.MODELS[name]
    m = loader()
    domains = sm.load_domains()
    res = {}
    for dom, d in domains.items():
        h = 12 if dom == "retail" else sm.H
        win = 200 if dom == "retail" else sm.CTX
        need_ctx = max(win, sm.CTX)
        vals = []
        for y in d["items"]:
            if len(y) < win + h:
                continue
            ctx_a, truth = y[-win - h:-h], y[-h:]
            if len(ctx_a) < need_ctx:
                ctx_a = np.pad(ctx_a, (need_ctx - len(ctx_a), 0), constant_values=ctx_a[0])
            ok = ~np.isnan(truth)
            try:
                q, levels = fcast(m, np.nan_to_num(ctx_a.astype(np.float64)), h)
                q = np.asarray(q)[:, -h:]
                if len(levels) < 3:      # point-only models have no tail score
                    continue
                vals.append(wql(truth[ok], q[:, ok], levels))
            except Exception:
                pass
        res[dom] = {"n": len(vals),
                    "wql_med": round(float(np.median(vals)), 4) if vals else None,
                    "wql_mean": round(float(np.mean(vals)), 4) if vals else None}
    res["meta"] = {"model": name, "protocol": "SML01 last-window; wql=mean-over-levels pinball"}
    save_metrics("small_wql", name, res)
    print(f"{name}: " + "; ".join(f"{d} wql_med={v['wql_med']}" for d, v in res.items() if d != "meta"))


if __name__ == "__main__":
    for name in sys.argv[1:]:
        try:
            run_model(name)
        except Exception as e:
            print(f"{name}: FAILED — {type(e).__name__}: {e}")
            save_metrics("small_wql", name, {"load_error": f"{type(e).__name__}: {str(e)[:200]}"})

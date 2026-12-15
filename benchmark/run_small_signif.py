"""SML18 — per-item MASE capture for paired-bootstrap significance testing.

Same protocol as run_small.py (SML01) but stores the per-item MASE vector
per domain so analyze_signif.py can run stratified paired bootstrap on
aligned items across models.

Run per venv, e.g.:
  .venv/bin/python        benchmark/run_small_signif.py timestral_5m chronos3_tiny ...
  .venv-small/bin/python  benchmark/run_small_signif.py timessm_10m ...
  .venv-toto/bin/python   benchmark/run_small_signif.py toto_base
  .venv-moirai/bin/python benchmark/run_small_signif.py moirai2_small

Evidence: benchmark/results/significance/<model>.npz (+ pairwise.json from analyzer)
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import importlib.util

_spec = importlib.util.spec_from_file_location("run_small", Path(__file__).parent / "run_small.py")
sm = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(sm)
from lib import mase  # noqa: E402

import os
ROOT = Path(__file__).parent / "results" / os.environ.get("SIGNIF_DIR", "significance")


def capture(name):
    loader, fcast = sm.MODELS[name]
    m = loader()
    domains = sm.load_domains()
    arrays = {}
    for dom, d in domains.items():
        h = 12 if dom == "retail" else sm.H
        win = 200 if dom == "retail" else sm.CTX
        need_ctx = max(win, sm.CTX)
        vals = np.full(len(d["items"]), np.nan)
        for i, y in enumerate(d["items"]):
            if len(y) < win + h:
                continue
            ctx_a, truth = y[-win - h:-h], y[-h:]
            if len(ctx_a) < need_ctx:
                ctx_a = np.pad(ctx_a, (need_ctx - len(ctx_a), 0), constant_values=ctx_a[0])
            train = np.nan_to_num(ctx_a)
            ok = ~np.isnan(truth)
            try:
                q, levels = fcast(m, np.nan_to_num(ctx_a.astype(np.float64)), h)
                med = np.asarray(q)[int(np.argmin(np.abs(np.array(levels) - 0.5)))][ok]
                vals[i] = mase(truth[ok], med, train, d["season"])
            except Exception:
                pass  # stays NaN — pairwise alignment drops it
        arrays[f"{dom}::mase"] = vals
        print(f"  {name} {dom}: {int(np.isfinite(vals).sum())}/{len(vals)} items")
    ROOT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(ROOT / f"{name}.npz", **arrays)


if __name__ == "__main__":
    for name in sys.argv[1:]:
        try:
            capture(name)
        except Exception as e:
            print(f"{name}: FAILED — {type(e).__name__}: {e}")

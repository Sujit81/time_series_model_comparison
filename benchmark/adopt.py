"""Adoption wrapper — top small forecasters with their measured sweet spots.

Uniform forecast() over the heterogeneous adapters, pre-configured from the
capability-matrix findings:

  - ctx defaults to the model's measured best (SML07): 256 wins on
    energy/weather/retail for nearly all models; pass domain="transport" or
    domain="stocks" to get that domain's winning ctx
  - NaN in context is pre-filled (forward/back fill + median) — 10 models
    tolerate NaN natively but toto crashes and nanoforecast/timessm_2_5m/ttm
    emit NaN bands, so fill is unconditional
  - h is capped at the model's hard limit (bolt<=64, nanoforecast<=48);
    over-cap calls warn and split into one capped call
  - fixed-ctx models (nanoforecast/ttm/fracast) are padded to 512

Usage (inside the venv that hosts the model — see benchmark/README.md):
  .venv/bin/python - <<'EOF'
  import sys; sys.path.insert(0, "benchmark")
  from adopt import get
  m = get("timestral_5m")                 # or chronos3_tiny / moirai2_small / ...
  out = m.forecast(y, h=24, domain="energy")
  print(out["median"], out["lo"], out["hi"])
  EOF
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import importlib.util

_spec = importlib.util.spec_from_file_location("run_small", Path(__file__).parent / "run_small.py")
sm = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(sm)

# Measured on SML07 (per-domain ctx sweep, median MASE) — "dom best ctx"
BEST_CTX = {
    #                          stocks energy weather transport retail
    "timestral_5m":      {"stocks": 1024, "energy": 256, "weather": 256, "transport": 256, "retail": 256, "default": 256},
    "chronos3_tiny":     {"stocks": 256, "energy": 256, "weather": 256, "transport": 128, "retail": 256, "default": 256},
    "chronos_bolt_tiny": {"stocks": 128, "energy": 256, "weather": 256, "transport": 1024, "retail": 256, "default": 256},
    "chronos_bolt_mini": {"stocks": 1024, "energy": 256, "weather": 256, "transport": 1024, "retail": 256, "default": 256},
    "moirai2_small":     {"stocks": 256, "energy": 256, "weather": 256, "transport": 1024, "retail": 256, "default": 256},
    "hirondel_7m":       {"stocks": 1024, "energy": 256, "weather": 256, "transport": 256, "retail": 256, "default": 256},
    "flowstate_r1":      {"stocks": 128, "energy": 256, "weather": 256, "transport": 1024, "retail": 256, "default": 256},
    "timessm_10m":       {"stocks": 1024, "energy": 256, "weather": 256, "transport": 1024, "retail": 256, "default": 256},
    "timessm_2_5m":      {"stocks": 128, "energy": 256, "weather": 256, "transport": 1024, "retail": 256, "default": 256},
    "toto_base":         {"stocks": 1024, "energy": 256, "weather": 256, "transport": 1024, "retail": 256, "default": 256},
    "fracast_0":         {"default": 512},   # fixed ctx — always padded to 512
    "nanoforecast_v05":  {"default": 512},   # fixed ctx
    "ttm_r2":            {"default": 512},   # fixed ctx, point forecast only
}

MAX_H = {"nanoforecast_v05": 48, "chronos_bolt_tiny": 64, "chronos_bolt_mini": 64}
FIXED_CTX = {"nanoforecast_v05": 512, "ttm_r2": 512, "fracast_0": 512}


def _fill_nan(y):
    """forward/back fill then median — keeps every model off its NaN path."""
    y = np.asarray(y, dtype=np.float64)
    if not np.isnan(y).any():
        return y
    idx = np.where(~np.isnan(y))[0]
    if len(idx) == 0:
        return np.zeros_like(y)
    filled = np.interp(np.arange(len(y)), idx, y[idx])  # ffill+bfill via interp on valid pts
    return filled


class Forecaster:
    def __init__(self, name):
        self.name = name
        loader, self._fcast = sm.MODELS[name]
        self._m = loader()
        self._fixed = FIXED_CTX.get(name)
        self._best = BEST_CTX.get(name, {"default": 256})

    def forecast(self, y, h=24, domain=None, ctx=None):
        """y: 1-D series. Returns {"median","lo","hi","levels","h"} numpy arrays."""
        h = int(h)
        cap = MAX_H.get(self.name)
        if cap is not None and h > cap:
            import warnings
            warnings.warn(f"{self.name} hard-caps h at {cap}; truncating h={h}->{cap}")
            h = cap
        y = _fill_nan(y)
        if self._fixed:                       # fixed-ctx adapters need exactly 512
            ctx_len = self._fixed
        else:
            ctx_len = ctx or self._best.get(domain, self._best["default"])
        ctx_a = y[-ctx_len:]
        if len(ctx_a) < ctx_len:              # short series: left-pad constant
            ctx_a = np.pad(ctx_a, (ctx_len - len(ctx_a), 0), constant_values=ctx_a[0])
        q, levels = self._fcast(self._m, ctx_a.astype(np.float64), h)
        q = np.asarray(q)
        pick = lambda lv: q[int(np.argmin(np.abs(np.array(levels) - lv)))][-h:]
        return {"median": pick(0.5), "lo": pick(0.1), "hi": pick(0.9),
                "levels": np.asarray(levels), "h": h, "model": self.name}


def get(name):
    """e.g. get("timestral_5m") — must run inside that model's venv."""
    if name not in sm.MODELS:
        raise KeyError(f"unknown model {name!r}; choices: {sorted(sm.MODELS)}")
    return Forecaster(name)


if __name__ == "__main__":
    name = sys.argv[1] if len(sys.argv) > 1 else "timestral_5m"
    m = get(name)
    rng = np.random.default_rng(0)
    y = np.cumsum(rng.normal(0, 1, 2000)) + 50
    y[500:520] = np.nan                      # drop a gap in, prove the fill path
    out = m.forecast(y, h=24, domain="energy")
    print(f"{name}: median[:4]={np.round(out['median'][:4], 3)} "
          f"lo[:2]={np.round(out['lo'][:2], 3)} hi[:2]={np.round(out['hi'][:2], 3)}")

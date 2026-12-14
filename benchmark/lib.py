"""Shared helpers for the timestral_vs_chronos3 benchmark.

Datasets (per plan.json), metrics (fev/GIFT-Eval-style definitions), timing and
memory measurement, and result writers. Imported by the phase runner scripts.
"""

from __future__ import annotations

import json
import time
import tracemalloc
from pathlib import Path

import numpy as np
import psutil

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
RESULTS = ROOT / "results"
DATA.mkdir(exist_ok=True)
RESULTS.mkdir(exist_ok=True)

MODEL_KEYS = ("timestral_209m", "chronos3_large")


# ---------------------------------------------------------------- results
def save_metrics(test_id: str, model_key: str, metrics: dict, raw: list[dict] | None = None) -> str:
    """Write metrics.json (+ optional raw.jsonl) under results/{test_id}/{model}/; returns the metrics path."""
    d = RESULTS / test_id / model_key
    d.mkdir(parents=True, exist_ok=True)
    (d / "metrics.json").write_text(json.dumps(metrics, indent=1, default=_jsonify) + "\n")
    if raw is not None:
        with open(d / "raw.jsonl", "w") as f:
            for row in raw:
                f.write(json.dumps(row, default=_jsonify) + "\n")
    return str(d / "metrics.json")


def _jsonify(o):
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, Path):
        return str(o)
    return str(o)


# ---------------------------------------------------------------- timing/mem
class Timer:
    """Elapsed wall time in seconds via context manager."""

    def __enter__(self):
        self.t0 = time.perf_counter()
        return self

    def __exit__(self, *exc):
        self.s = time.perf_counter() - self.t0
        return False


def rss_mb() -> float:
    return psutil.Process().memory_info().rss / 1e6


def timed(fn, repeats: int = 5, warmup: int = 1):
    """Run fn warmup+repeats times -> (result, p50_s, p95_s, max_s, all_times)."""
    for _ in range(warmup):
        fn()
    times = []
    out = None
    for _ in range(repeats):
        t0 = time.perf_counter()
        out = fn()
        times.append(time.perf_counter() - t0)
    arr = np.array(times)
    return out, float(np.percentile(arr, 50)), float(np.percentile(arr, 95)), float(arr.max()), times


def peak_rss(fn):
    """Peak process RSS delta (MB) while fn runs (tracemalloc-free, sampled)."""
    base = rss_mb()
    out = fn()
    return out, max(0.0, rss_mb() - base)


# ---------------------------------------------------------------- datasets
def _save_npz(name: str, **arrays) -> Path:
    p = DATA / f"{name}.npz"
    np.savez(p, **arrays)
    return p


def gen_syn_trend_seasonal(t: int = 3000, seed: int = 0) -> dict:
    """trend + daily(24) & weekly(168) seasonality + noise; hourly-like."""
    rng = np.random.default_rng(seed)
    x = np.arange(t)
    y = (
        50
        + 0.01 * x
        + 10 * np.sin(2 * np.pi * x / 24)
        + 5 * np.sin(2 * np.pi * x / 168 + 1)
        + rng.normal(0, 1.5, t)
    )
    return {"target": y.astype(np.float64), "freq": "h", "seasonal_period": 24}


def gen_syn_level_shift(t: int = 2000, seed: int = 1) -> dict:
    """random walk + level shift at 80% + spikes."""
    rng = np.random.default_rng(seed)
    y = np.cumsum(rng.normal(0, 1, t)) + 100
    y[int(0.8 * t) :] += 40  # level shift
    spikes = rng.choice(t, 12, replace=False)
    y[spikes] += rng.choice([-1, 1], 12) * rng.uniform(15, 30, 12)
    return {"target": y.astype(np.float64), "freq": "D", "seasonal_period": 7}


def gen_syn_intermittent(t: int = 1500, seed: int = 2) -> dict:
    """zero-inflated count demand (nonneg integers)."""
    rng = np.random.default_rng(seed)
    lam = 2 + 1.5 * np.sin(2 * np.pi * np.arange(t) / 7)
    demand = rng.poisson(np.clip(lam, 0.05, None), t)
    mask = rng.random(t) < 0.6  # 60% zeros
    y = np.where(mask, 0, demand)
    return {"target": y.astype(np.float64), "freq": "D", "seasonal_period": 7, "integer": True, "nonneg": True}


def gen_syn_missing(t: int = 2000, seed: int = 3) -> dict:
    """AR(1) + seasonality; 15% random NaN + one 50-step gap block."""
    rng = np.random.default_rng(seed)
    x = np.arange(t)
    eps = rng.normal(0, 1, t)
    y = np.empty(t)
    y[0] = eps[0]
    for i in range(1, t):
        y[i] = 0.8 * y[i - 1] + eps[i]
    y = 20 + y * 3 + 8 * np.sin(2 * np.pi * x / 24)
    miss = rng.random(t) < 0.15
    y[miss] = np.nan
    gap = slice(t // 2, t // 2 + 50)
    y[gap] = np.nan
    return {"target": y.astype(np.float64), "freq": "h", "seasonal_period": 24, "missing_pct": float(np.isnan(y).mean() * 100)}


def gen_syn_multivariate(t: int = 2000, h: int = 96, seed: int = 4) -> dict:
    """3 correlated variates + 1 past covariate + 1 known-future covariate (T+H) + 1 categorical."""
    rng = np.random.default_rng(seed)
    x = np.arange(t + h)
    base = np.sin(2 * np.pi * x / 24) + 0.5 * np.sin(2 * np.pi * x / 168)
    shared = rng.normal(0, 1, t + h).cumsum() * 0.1
    v1 = 10 * base + shared + rng.normal(0, 0.5, t + h)
    v2 = 5 * base - 0.5 * shared + rng.normal(0, 0.7, t + h)
    v3 = 2 * base + 0.3 * np.roll(shared, 12) + rng.normal(0, 0.4, t + h)
    past_cov = rng.normal(0, 1, t)  # known only over context
    known_cov = np.sin(2 * np.pi * x / 168) > 0  # calendar-ish, known T+H
    cat = (x // 24 % 5).astype(float)  # 5-level categorical over T+H
    return {
        "target": np.stack([v1[:t], v2[:t], v3[:t]]),  # (3, T)
        "past_covariates": past_cov[None, :],  # (1, T)
        "known_covariates": known_cov[None, :].astype(float),  # (1, T+H)
        "categorical_known_covariates": cat[None, :],  # (1, T+H)
        "future_known_covariates": known_cov[None, t:].astype(float),  # (1, H)
        "freq": "h",
        "seasonal_period": 24,
    }


def load_electricity_price(cache: bool = True) -> "tuple":
    """Download (once) the autogluon electricity_price train/test parquet used in the chronos README."""
    import pandas as pd

    tr, te = DATA / "electricity_price_train.parquet", DATA / "electricity_price_test.parquet"
    if not (cache and tr.exists()):
        pd.read_parquet(
            "https://autogluon.s3.amazonaws.com/datasets/timeseries/electricity_price/train.parquet"
        ).to_parquet(tr)
    if not (cache and te.exists()):
        pd.read_parquet(
            "https://autogluon.s3.amazonaws.com/datasets/timeseries/electricity_price/test.parquet"
        ).to_parquet(te)
    return pd.read_parquet(tr), pd.read_parquet(te)


def load_airpassengers(cache: bool = True) -> "pd.DataFrame":
    import pandas as pd

    p = DATA / "AirPassengers.csv"
    if not (cache and p.exists()):
        pd.read_csv(
            "https://autogluon.s3.us-west-2.amazonaws.com/datasets/timeseries/misc/AirPassengers.csv"
        ).to_csv(p, index=False)
    df = pd.read_csv(p)
    df["Month"] = pd.to_datetime(df["Month"])
    return df


GENERATORS = {
    "syn_trend_seasonal": gen_syn_trend_seasonal,
    "syn_level_shift": gen_syn_level_shift,
    "syn_intermittent": gen_syn_intermittent,
    "syn_missing": gen_syn_missing,
    "syn_multivariate": gen_syn_multivariate,
}


def get_dataset(ds_id: str):
    if ds_id in GENERATORS:
        return GENERATORS[ds_id]()
    if ds_id == "electricity_price":
        return load_electricity_price()
    if ds_id == "airpassengers":
        return load_airpassengers()
    raise KeyError(ds_id)


# ---------------------------------------------------------------- metrics
def mase(y_true, y_pred, y_train, seasonality: int = 1) -> float:
    y_true, y_pred, y_train = map(lambda a: np.asarray(a, dtype=np.float64), (y_true, y_pred, y_train))
    naive = np.abs(y_train[seasonality:] - y_train[:-seasonality]).mean()
    return float(np.abs(y_true - y_pred).mean() / (naive + 1e-12))


def smape(y_true, y_pred) -> float:
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    return float((2 * np.abs(y_true - y_pred) / (np.abs(y_true) + np.abs(y_pred) + 1e-12)).mean() * 100)


def rmse(y_true, y_pred) -> float:
    return float(np.sqrt(np.mean((np.asarray(y_true, float) - np.asarray(y_pred, float)) ** 2)))


def pinball(y_true, q_pred, level: float) -> float:
    y_true, q_pred = np.asarray(y_true, float), np.asarray(q_pred, float)
    diff = y_true - q_pred
    return float(np.maximum(level * diff, (level - 1) * diff).mean())


def wql(y_true, quantile_preds, levels) -> float:
    """Weighted quantile loss (GIFT-Eval style): 2 * sum pinball / sum |y|."""
    y_true = np.asarray(y_true, float)
    total = sum(pinball(y_true, qp, lv) for qp, lv in zip(quantile_preds, levels))
    # mean over levels so models with different quantile counts are comparable
    return float(2 * total / len(levels) / (np.abs(y_true).sum() / len(y_true) + 1e-12))


def crps_from_quantiles(y_true, quantile_preds, levels) -> float:
    """CRPS approximated by integrating pinball loss over the quantile grid."""
    losses = [pinball(y_true, qp, lv) for qp, lv in zip(quantile_preds, levels)]
    return float(np.trapezoid(losses, np.asarray(levels)) * 2)


def picp(y_true, lo, hi) -> float:
    """Prediction interval coverage probability (fraction)."""
    y_true, lo, hi = np.asarray(y_true, float), np.asarray(lo, float), np.asarray(hi, float)
    return float(((y_true >= lo) & (y_true <= hi)).mean())


def mpiw(lo, hi) -> float:
    """Mean prediction interval width."""
    return float(np.mean(np.asarray(hi, float) - np.asarray(lo, float)))


def monotone_ok(quantiles, axis=-1, tol: float = 1e-6) -> bool:
    q = np.asarray(quantiles, float)
    return bool((np.diff(q, axis=axis) >= -tol).all())

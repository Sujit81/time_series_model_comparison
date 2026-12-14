"""Saturn-1M evaluation on the same domain data as run_domains.py.

Saturn is NOT a value forecaster: it encodes a window into a frozen state
embedding (96-d) for light heads. We therefore evaluate its intended mode —
a fitted ridge probe over pooled embeddings — and flag it clearly against
the zero-shot rows of Chronos-3 / Timestral.

SAT01 load+embed smoke (params, shapes, channels)
SAT02 probe forecast MASE per domain (saturn embeddings -> h-step direct)
SAT03 same-protocol probe on Chronos-3 embeddings (representation head-to-head)
SAT04 event-anticipation AUC per domain (spike in next h) — saturn vs chronos
SAT05 size / speed / memory vs the two forecasters

Run: python benchmark/run_saturn.py [test ...]
"""
from __future__ import annotations

import json
import sys
import time
import tracemalloc
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
from lib import mase, save_metrics

ROOT = Path(__file__).parent
CTX, H, WIN_PER_ITEM = 512, 24, 15
RIDGE_LAM = 1.0


def load_domains():
    """Same loaders as run_domains.py."""
    spec = ROOT / "run_domains.py"
    import importlib.util
    m = importlib.util.spec_from_file_location("run_domains", spec)
    mod = importlib.util.module_from_spec(m); m.loader.exec_module(mod)
    return {
        "stocks": mod.stocks(), "energy": mod.chronos_ds("monash_electricity_hourly"),
        "weather": mod.chronos_ds("monash_weather", season=7),
        "transport": mod.chronos_ds("uber_tlc_hourly"),
        "retail": mod.chronos_ds("dominick", ctx=200, h=12, season=52),
    }


def windows(hist, h, win=CTX, per_item=WIN_PER_ITEM):
    """(window, target-vector) pairs: window ends at t, target is next h steps."""
    n = len(hist)
    ends = np.arange(win, n - h + 1)
    stride = max(1, len(ends) // per_item)
    for t in ends[::stride]:
        yield hist[t - win:t], hist[t:t + h]


def ridge_fit(X, Y, lam=RIDGE_LAM):
    Xs = (X - X.mean(0)) / (X.std(0) + 1e-8)
    A = Xs.T @ Xs + lam * np.eye(Xs.shape[1])
    return X.mean(0), X.std(0) + 1e-8, np.linalg.solve(A, Xs.T @ Y)


def ridge_predict(model, X):
    mu, sd, W = model
    return ((X - mu) / sd) @ W


def embed_windows_saturn(sm, windows_list, pool="middle"):
    """windows_list: list of 1-d arrays len<=512 -> (n,96) embeddings.

    Default pool="middle": the readout CAFE selects for saturn-1m/10m/20m
    (block-4 hidden state, pre-final-norm, mean over patches per channel).
    """
    x = torch.stack([torch.as_tensor(np.pad(w, (512 - len(w), 0)),
                                      dtype=torch.float32) for w in windows_list])
    z = saturn.embed(sm, x[:, :, None], pool=pool).numpy()
    return z[:, 0, :] if z.ndim == 3 else z


def embed_windows_chronos(cm, windows_list):
    """Same windows through Chronos-3 encoder -> mean-pooled (n,d_model)."""
    arr = [np.asarray(w, dtype=np.float32)[None] for w in windows_list]
    embs, _ = cm.embed(arr, batch_size=64)
    return np.stack([e[0].mean(0).numpy() for e in embs])


def auc(scores, labels):
    order = np.argsort(scores)
    ranks = np.empty_like(order, dtype=float); ranks[order] = np.arange(len(scores)) + 1
    pos = labels == 1
    n_pos, n_neg = pos.sum(), (~pos).sum()
    return (ranks[pos].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg) if n_pos and n_neg else np.nan


def sat01(sm):
    n_params = sum(p.numel() for p in sm.parameters())
    uni = saturn.embed(sm, torch.randn(4, 512, 1)).shape
    multi = saturn.embed(sm, torch.randn(4, 512, 5)).shape
    short = saturn.embed(sm, torch.randn(2, 100, 1)).shape  # non-512 input
    save_metrics("saturn", "SAT01_load_embed", {
        "params": n_params, "uni_embed_shape": list(uni),
        "multi_embed_shape": list(multi), "short_window_shape": list(short),
        "under_1m": n_params < 1_000_000})


def probe_domain(dom, d, embed_fn, h_default=24):
    """Fit ridge on pooled windows; score final-h of each item -> MASE list.

    Targets are predicted in window-normalized space (each window z-scored,
    target scaled by the same stats, prediction un-scaled) — the standard
    protocol for forecast heads on scale-invariant encoders like Saturn.
    """
    h = 12 if dom == "retail" else h_default
    win = 200 if dom == "retail" else CTX
    Xtr, Ytr, tests = [], [], []
    for sid, y, cov in d["items"]:
        y = np.asarray(y, dtype=np.float64)
        hist = np.nan_to_num(y[:-h])
        truth = y[-h:]
        if len(hist) < win:
            continue
        for w, tgt in windows(hist, h, win):
            if len(w) == win and len(tgt) == h:
                mu = w.mean()
                sd = max(w.std(), (w.max() - w.min()) * 0.02, 1e-3)
                Xtr.append(w); Ytr.append((tgt - mu) / sd)
        ctx_w = hist[-win:]
        tests.append((ctx_w, truth, hist, ctx_w.mean(),
                      max(ctx_w.std(), (ctx_w.max() - ctx_w.min()) * 0.02, 1e-3)))
    if not Xtr:
        return None
    Ztr = embed_fn(Xtr)
    Zte = embed_fn([t[0] for t in tests])
    model = ridge_fit(Ztr, np.stack(Ytr))
    pred = ridge_predict(model, Zte)
    truth_n = np.stack([(t[1] - t[3]) / t[4] for t in tests])
    rmse_n = float(np.sqrt(((pred - truth_n) ** 2).mean()))
    degen = sum(1 for t in tests
                if np.abs(t[2][d["season"]:] - t[2][:-d["season"]]).mean() < 1e-6)
    return ([mase(t[1], p * t[4] + t[3], t[2], d["season"]) for t, p in zip(tests, pred)],
            rmse_n, degen)


def sat02(sm, domains):
    out = {}
    for dom, d in domains.items():
        res = probe_domain(dom, d, lambda ws: embed_windows_saturn(sm, ws))
        rows, rmse_n, degen = res if res else (None, None, 0)
        out[dom] = ({"probe_mase": round(float(np.nanmean(rows)), 4),
                     "probe_mase_med": round(float(np.nanmedian(rows)), 4),
                     "rmse_norm": round(rmse_n, 4),
                     "n_items": len(rows), "n_degenerate_mase": degen}
                    if rows else {"error": "no windows"})
    save_metrics("saturn", "SAT02_probe_forecast", out)


def sat03(cm, domains):
    out = {}
    for dom, d in domains.items():
        res = probe_domain(dom, d, lambda ws: embed_windows_chronos(cm, ws))
        rows, rmse_n, degen = res if res else (None, None, 0)
        out[dom] = ({"probe_mase": round(float(np.nanmean(rows)), 4),
                     "probe_mase_med": round(float(np.nanmedian(rows)), 4),
                     "rmse_norm": round(rmse_n, 4),
                     "n_items": len(rows), "n_degenerate_mase": degen}
                    if rows else {"error": "no windows"})
    save_metrics("saturn", "SAT03_chronos_embed_probe", out)


def sat04(sm, cm, domains):
    """Event anticipation: does next-h contain a move > p90 of context? AUC."""
    out = {}
    for dom in ("energy", "transport", "stocks"):
        d = domains[dom]
        Xtr, Ltr, Xte, Lte = [], [], [], []
        for sid, y, cov in d["items"]:
            y = np.asarray(y, dtype=np.float64)
            hist = np.nan_to_num(y[:-H]); truth = y[-H:]
            if len(hist) < CTX:
                continue
            def lab(win_ctx, tgt):
                return int(np.abs(tgt - np.median(win_ctx)).max() > np.quantile(win_ctx, 0.9))
            for w, tgt in windows(hist, H):
                if len(w) == CTX and len(tgt) == H:
                    Xtr.append(w); Ltr.append(lab(w, tgt))
            ctx_w = hist[-CTX:]
            Xte.append(ctx_w); Lte.append(lab(ctx_w, truth))
        if not Xtr or len(set(Lte)) < 2:
            out[dom] = {"error": "insufficient"}; continue
        for name, fn in (("saturn_middle", lambda ws: embed_windows_saturn(sm, ws)),
                         ("saturn_attn", lambda ws: embed_windows_saturn(sm, ws, pool="attn")),
                         ("chronos", lambda ws: embed_windows_chronos(cm, ws))):
            Ztr, Zte = fn(Xtr), fn(Xte)
            m = ridge_fit(Ztr, np.array(Ltr, dtype=float)[:, None])
            out.setdefault(dom, {})[name] = round(float(auc(ridge_predict(m, Zte).ravel(), np.array(Lte))), 4)
        out[dom]["pos_rate"] = round(float(np.mean(Lte)), 3)
    save_metrics("saturn", "SAT04_event_anticipation", out)


def stats_embed(windows_list):
    """Raw-statistics baseline: no encoder, just window moments — the honest floor."""
    feats = []
    for w in windows_list:
        w = np.asarray(w)
        d = np.diff(w)
        feats.append([w.mean(), w.std(), w.min(), w.max(), w[-1], w[-1] - w[0],
                      np.abs(d).mean(), d.std(), np.quantile(w, 0.9), np.quantile(w, 0.1)])
    return np.stack(feats)


def sat06(domains):
    """Stats-only baseline for SAT04 — what a no-encoder probe achieves."""
    out = {}
    for dom in ("energy", "transport", "stocks"):
        d = domains[dom]
        Xtr, Ltr, Xte, Lte = [], [], [], []
        for sid, y, cov in d["items"]:
            y = np.asarray(y, dtype=np.float64)
            hist = np.nan_to_num(y[:-H]); truth = y[-H:]
            if len(hist) < CTX:
                continue
            def lab(win_ctx, tgt):
                return int(np.abs(tgt - np.median(win_ctx)).max() > np.quantile(win_ctx, 0.9))
            for w, tgt in windows(hist, H):
                if len(w) == CTX and len(tgt) == H:
                    Xtr.append(w); Ltr.append(lab(w, tgt))
            ctx_w = hist[-CTX:]
            Xte.append(ctx_w); Lte.append(lab(ctx_w, truth))
        if not Xtr or len(set(Lte)) < 2:
            out[dom] = {"error": "insufficient"}; continue
        Ztr, Zte = stats_embed(Xtr), stats_embed(Xte)
        m = ridge_fit(Ztr, np.array(Ltr, dtype=float)[:, None])
        out[dom] = {"stats_auc": round(float(auc(ridge_predict(m, Zte).ravel(),
                                               np.array(Lte))), 4),
                    "pos_rate": round(float(np.mean(Lte)), 3)}
    save_metrics("saturn", "SAT06_stats_baseline", out)


def sat05(sm, tm, cm):
    res = {}
    for name, p in (("saturn-1m", sum(x.numel() for x in sm.parameters())),
                    ("timestral-209m", sum(x.numel() for x in tm.model.parameters())
                     if hasattr(tm, "model") else np.nan),
                    ("chronos-3-large", sum(x.numel() for x in cm.model.parameters())
                     if hasattr(cm, "model") else np.nan)):
        res[name] = {"params": int(p) if not np.isnan(p) else None}
    x = torch.randn(64, 512, 1)
    saturn.embed(sm, x)  # warm
    tracemalloc.start(); t0 = time.time()
    z = saturn.embed(sm, x)
    res["saturn-1m"]["embed_s_per_window"] = round((time.time() - t0) / 64, 4)
    res["saturn-1m"]["peak_alloc_mb"] = round(tracemalloc.get_traced_memory()[1] / 1e6, 1)
    tracemalloc.stop()
    save_metrics("saturn", "SAT05_size_speed", res)


if __name__ == "__main__":
    import saturn
    which = sys.argv[1:] or ["SAT01", "SAT02", "SAT03", "SAT04", "SAT05"]
    sm = saturn.load_pretrained("saturn-1m", device="cpu")
    if "SAT01" in which:
        sat01(sm); print("SAT01 done")
    domains = None
    if any(t in which for t in ("SAT02", "SAT03", "SAT04", "SAT06")):
        domains = load_domains()
    if "SAT06" in which:
        sat06(domains); print("SAT06 done")
    if "SAT02" in which:
        sat02(sm, domains); print("SAT02 done")
    if "SAT03" in which or "SAT04" in which or "SAT05" in which:
        from chronos import Chronos3Pipeline
        cm = Chronos3Pipeline.from_pretrained("amazon/chronos-3-large", device_map="cpu")
    if "SAT03" in which:
        sat03(cm, domains); print("SAT03 done")
    if "SAT04" in which:
        sat04(sm, cm, domains); print("SAT04 done")
    if "SAT05" in which:
        from timestral import TimestralForecaster
        tm = TimestralForecaster.from_pretrained("mistralai/Timestral-209M", device="cpu")
        sat05(sm, tm, cm); print("SAT05 done")

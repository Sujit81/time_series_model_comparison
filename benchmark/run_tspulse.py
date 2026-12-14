"""TSPulse-r1 encoder eval — Saturn protocol (probe forecast + event AUC).

Runs in .venv-small (tsfm_public lives there):
  .venv-small/bin/python benchmark/run_tspulse.py [TS01 TS02 TS04 TS05]

Reads results/domains_cache.npz; reuses ridge/auc/stats helpers from run_saturn.py.
backbone_hidden_state (B,1,3312) is the pooled window embedding.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
import importlib.util

_spec = importlib.util.spec_from_file_location("run_saturn", Path(__file__).parent / "run_saturn.py")
sat = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(sat)
from lib import save_metrics  # noqa: E402

ROOT = Path(__file__).parent
CTX, H, WIN_PER_ITEM = 512, 24, 15


def load_domains():
    z = np.load(ROOT / "results" / "domains_cache.npz")
    out = {}
    for dom in ("stocks", "energy", "weather", "transport", "retail"):
        n = int(z[f"{dom}::n"][0]); seas = int(z[f"{dom}::season"][0])
        out[dom] = {"items": [(f"{dom}{i}", z[f"{dom}::{i}::y"], None) for i in range(n)],
                    "season": seas}
    return out


def embed_tspulse(m, windows_list, ctx=CTX, bs=16):
    """windows -> (n,3312) via backbone_hidden_state; windows shorter than
    ctx are left-padded with zeros. Small batches: large B trips a loc/scale
    broadcast bug in this revision's inverse unscale."""
    x = torch.stack([torch.as_tensor(np.pad(np.asarray(w)[-ctx:], (ctx - min(len(w), ctx), 0)),
                                      dtype=torch.float32) for w in windows_list])
    rng = np.random.default_rng(0)
    outs = []
    with torch.no_grad():
        for i in range(0, len(x), bs):
            chunk = x[i:i + bs, :, None]
            try:
                outs.append(m(past_values=chunk).backbone_hidden_state)
            except RuntimeError:
                # degenerate (near-constant) windows trip the revision's
                # inverse-unscale broadcast; jitter lets them through
                for j in range(len(chunk)):
                    w = chunk[j:j + 1].clone()
                    try:
                        outs.append(m(past_values=w).backbone_hidden_state)
                    except RuntimeError:
                        w = w + torch.as_tensor(
                            rng.standard_normal(w.shape), dtype=torch.float32) * 1e-4
                        outs.append(m(past_values=w).backbone_hidden_state)
    return torch.cat(outs).reshape(len(windows_list), -1).numpy()


def ts01(m):
    n_params = sum(p.numel() for p in m.parameters())
    x = torch.randn(4, 512, 1)
    with torch.no_grad():
        e1 = m(past_values=x).backbone_hidden_state.shape
        try:
            e3 = list(m(past_values=x.repeat(1, 1, 3)).backbone_hidden_state.shape)
        except RuntimeError as e:
            e3 = f"FAIL: {str(e)[:60]}"
    save_metrics("tspulse", "TS01_load_embed", {
        "params": n_params, "embed_uni": list(e1), "embed_multi": e3,
        "checkpoint": "ibm-granite/granite-timeseries-tspulse-r1 @ tspulse-hybrid-dualhead-512-p8-r1",
        "context_length": 512, "d_model": 24, "emb_dim": 3312,
        "note": "num_input_channels=1; multi-channel raises a broadcast bug in this revision's scaler.inverse"})
    print(f"TS01: {n_params:,} params; (4,512,1)->{e1}; multi={e3}")


def ts02(m, domains):
    out = {}
    for dom, d in domains.items():
        res = sat.probe_domain(dom, d, lambda ws: embed_tspulse(m, ws))
        rows, rmse_n, degen = res if res else (None, None, 0)
        out[dom] = ({"probe_mase": round(float(np.nanmean(rows)), 4),
                     "probe_mase_med": round(float(np.nanmedian(rows)), 4),
                     "rmse_norm": round(rmse_n, 4),
                     "n_items": len(rows), "n_degenerate_mase": degen}
                    if rows else {"error": "no windows"})
    save_metrics("tspulse", "TS02_probe_forecast", out)
    print(f"TS02: {out}")


def ts04(m, domains):
    """Event anticipation AUC: tspulse vs stats floor (same labels as SAT04)."""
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
            for w, tgt in sat.windows(hist, H):
                if len(w) == CTX and len(tgt) == H:
                    Xtr.append(w); Ltr.append(lab(w, tgt))
            ctx_w = hist[-CTX:]
            Xte.append(ctx_w); Lte.append(lab(ctx_w, truth))
        if not Xtr or len(set(Lte)) < 2:
            out[dom] = {"error": "insufficient"}; continue
        for name, fn in (("tspulse", lambda ws: embed_tspulse(m, ws)),
                         ("stats", sat.stats_embed)):
            Ztr, Zte = fn(Xtr), fn(Xte)
            mm = sat.ridge_fit(Ztr, np.array(Ltr, dtype=float)[:, None])
            out.setdefault(dom, {})[name] = round(float(sat.auc(
                sat.ridge_predict(mm, Zte).ravel(), np.array(Lte))), 4)
        out[dom]["pos_rate"] = round(float(np.mean(Lte)), 3)
    save_metrics("tspulse", "TS04_event_anticipation", out)
    print(f"TS04: {out}")


def ts05(m):
    x = torch.randn(64, 512, 1)
    with torch.no_grad():
        m(past_values=x)  # warm
        t0 = time.time()
        m(past_values=x)
    save_metrics("tspulse", "TS05_size_speed", {
        "params": int(sum(p.numel() for p in m.parameters())),
        "embed_s_per_window": round((time.time() - t0) / 64, 4)})
    print("TS05 done")


if __name__ == "__main__":
    from tsfm_public.models.tspulse import TSPulseForReconstruction
    which = sys.argv[1:] or ["TS01", "TS02", "TS04", "TS05"]
    m = TSPulseForReconstruction.from_pretrained(
        "ibm-granite/granite-timeseries-tspulse-r1",
        revision="tspulse-hybrid-dualhead-512-p8-r1").eval()
    domains = None
    if "TS01" in which:
        ts01(m)
    if any(t in which for t in ("TS02", "TS04")):
        domains = load_domains()
    if "TS02" in which:
        ts02(m, domains)
    if "TS04" in which:
        ts04(m, domains)
    if "TS05" in which:
        ts05(m)

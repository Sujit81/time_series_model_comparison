"""SML20 — forecaster embeddings vs dedicated encoders (Saturn protocol).

Runs the same frozen-embedding probes used for Saturn/TSPulse on the three
forecasters that expose embedding handles:

  ttm_r2        backbone_hidden_state (B,1,8,192)  [.venv-small]
  flowstate_r1  backbone_hidden_state (B,1,512)    [.venv-small]
  chronos3_tiny embed() -> (B,34,384) mean-pooled  [.venv]

E01: probe forecast (ridge on frozen embedding -> next-window values; rmse_norm)
E02: event anticipation AUC vs stats floor (same labels as TS04/SAT04)
E03: dims + windows/sec

  .venv-small/bin/python benchmark/run_small_embed.py ttm_r2 flowstate_r1
  .venv/bin/python       benchmark/run_small_embed.py chronos3_tiny

Evidence: benchmark/results/small_embed/<model>/<probe>/metrics.json
Reference numbers: saturn weather rmse_norm 0.58, tspulse 0.83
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
_spec2 = importlib.util.spec_from_file_location("run_tspulse", Path(__file__).parent / "run_tspulse.py")
tsp = importlib.util.module_from_spec(_spec2); _spec2.loader.exec_module(tsp)
_spec3 = importlib.util.spec_from_file_location("run_small", Path(__file__).parent / "run_small.py")
sm = importlib.util.module_from_spec(_spec3); _spec3.loader.exec_module(sm)
from lib import save_metrics  # noqa: E402

CTX, H = 512, 24


def _pad(w, ctx=CTX):
    w = np.asarray(w)[-ctx:]
    return np.pad(w, (ctx - len(w), 0))


def embed_ttm(m, windows_list, bs=16):
    x = torch.stack([torch.as_tensor(_pad(w), dtype=torch.float32) for w in windows_list])
    outs = []
    with torch.no_grad():
        for i in range(0, len(x), bs):
            out = m(past_values=x[i:i + bs, :, None])
            outs.append(out.backbone_hidden_state.reshape(len(out.backbone_hidden_state), -1))
    return torch.cat(outs).numpy()


def embed_flowstate(m, windows_list, bs=16):
    x = torch.stack([torch.as_tensor(_pad(w), dtype=torch.float32) for w in windows_list])
    outs = []
    with torch.no_grad():
        for i in range(0, len(x), bs):
            out = m(past_values=x[i:i + bs, :, None], prediction_length=H)
            # backbone_hidden_state is (1, B, 512) — batch is dim 1
            outs.append(out.backbone_hidden_state.squeeze(0).reshape(x[i:i + bs].shape[0], -1))
    return torch.cat(outs).numpy()


def embed_c3tiny(m, windows_list):
    """chronos-3-tiny embed(): (B,1,T) -> (B,S,384); mean-pool S. Batch=1 per window."""
    outs = []
    with torch.no_grad():
        for w in windows_list:
            e, _ls = m.embed(torch.as_tensor(_pad(w), dtype=torch.float32)[None, None])
            e = e[0] if isinstance(e, list) else e
            outs.append(np.asarray(e).reshape(e.shape[0], -1, e.shape[-1]).mean(axis=1))
    return np.concatenate(outs)


EMBEDS = {"ttm_r2": embed_ttm, "flowstate_r1": embed_flowstate, "chronos3_tiny": embed_c3tiny}


def e01(name, m):
    domains = tsp.load_domains()
    fn = EMBEDS[name]
    out = {}
    for dom, d in domains.items():
        res = sat.probe_domain(dom, d, lambda ws: fn(m, ws))
        rows, rmse_n, degen = res if res else (None, None, 0)
        out[dom] = ({"probe_mase": round(float(np.nanmean(rows)), 4),
                     "probe_mase_med": round(float(np.nanmedian(rows)), 4),
                     "rmse_norm": round(rmse_n, 4),
                     "n_items": len(rows), "n_degenerate_mase": degen}
                    if rows else {"error": "no windows"})
    save_metrics(f"small_embed/{name}", "E01_probe_forecast", out)
    print(f"  {name} E01: {out}")


def e02(name, m):
    domains = tsp.load_domains()
    fn = EMBEDS[name]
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
        for tag, f in ((name, lambda ws: fn(m, ws)), ("stats", sat.stats_embed)):
            Ztr, Zte = f(Xtr), f(Xte)
            mm = sat.ridge_fit(Ztr, np.array(Ltr, dtype=float)[:, None])
            out.setdefault(dom, {})[tag] = round(float(sat.auc(
                sat.ridge_predict(mm, Zte).ravel(), np.array(Lte))), 4)
        out[dom]["pos_rate"] = round(float(np.mean(Lte)), 3)
    save_metrics(f"small_embed/{name}", "E02_event_auc", out)
    print(f"  {name} E02: {out}")


def e03(name, m):
    fn = EMBEDS[name]
    ws = [np.random.default_rng(0).standard_normal(CTX) for _ in range(8)]
    e = fn(m, ws)
    t0 = time.time(); fn(m, ws)
    save_metrics(f"small_embed/{name}", "E03_dims_speed",
                 {"embed_dim": int(e.shape[1]), "shape": list(e.shape),
                  "ms_per_window": round((time.time() - t0) / 8 * 1000, 1),
                  "params": int(sum(p.numel() for p in m.parameters()))
                  if hasattr(m, "parameters") else None})
    print(f"  {name} E03: dim={e.shape[1]}")


if __name__ == "__main__":
    for name in sys.argv[1:]:
        if name not in EMBEDS:
            print(f"{name}: no embed path registered"); continue
        try:
            loader, _ = sm.MODELS[name]
            m = loader()
            e01(name, m); e02(name, m); e03(name, m)
        except Exception as e:
            print(f"{name}: FAILED — {type(e).__name__}: {e}")
            save_metrics(f"small_embed/{name}", "error", {"err": str(e)[:200]})

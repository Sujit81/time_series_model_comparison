"""Small-model domain benchmark — same protocol as run_domains.py.

One file, runnable from any of the three venvs:
  .venv/bin/python benchmark/run_small.py timestral_5m chronos3_tiny chronos_bolt_tiny chronos_bolt_mini
  .venv-small/bin/python benchmark/run_small.py timessm_10m nanoforecast_v05 fracast_0 timeh2o_tiny hirondel_7m timessm_2_5m ttm_r2 flowstate_r1
  .venv-toto/bin/python benchmark/run_small.py toto_base
  .venv-moirai/bin/python benchmark/run_small.py moirai2_small

Reads benchmark/results/domains_cache.npz (dump_domain_cache.py first).
Each model: lazy load -> per item forecast last h -> MASE (median),
PICP@80 (0.1/0.9 quantiles), latency -> save_metrics("small_models", model, ...).
"""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from lib import Timer, mase, picp, save_metrics

ROOT = Path(__file__).parent
CACHE = ROOT / "results" / os.environ.get("DOM_CACHE", "domains_cache.npz")
CTX, H = 512, 24


def load_domains():
    z = np.load(CACHE)
    out = {}
    for dom in ("stocks", "energy", "weather", "transport", "retail"):
        n = int(z[f"{dom}::n"][0]); seas = int(z[f"{dom}::season"][0])
        items = [z[f"{dom}::{i}::y"] for i in range(n)]
        out[dom] = {"items": items, "season": seas}
    return out


# ---- adapters: each returns (quantiles (Q,h), levels) or (median, q10, q90) ----

def _timestral_forecast(m, ctx, h):
    fc = m.forecast(ctx, prediction_length=h)
    return fc.quantiles.numpy()[0, 0].T, list(m.quantile_levels)


def _chronos_forecast(m, ctx, h):
    pr = m.predict(ctx.astype(np.float32)[None, None], prediction_length=h, batch_size=8)
    return pr[0][0].numpy(), list(m.quantiles)


def _timessm_forecast(m, ctx, h):
    import torch
    with torch.no_grad():
        r = m.forecast(torch.as_tensor(ctx, dtype=torch.float32)[None], n=h)
    q = r["quantiles_denorm"].detach().numpy()[0].T  # (B,n,Q) -> (Q,h)
    levels = r["quantile_levels"]
    levels = levels.detach().tolist() if torch.is_tensor(levels) else list(levels)
    return q, levels


def _nanoforecast_forecast(m, ctx, h):
    # prediction_length is baked at 48; request max(h,48) then slice
    r = m.predict(np.asarray(ctx, dtype=np.float32), horizon=max(h, 48), freq=1, num_samples=1)
    q = np.asarray(r["quantiles"])  # (..., Q, horizon)
    q = q.reshape(-1, q.shape[-1]) if q.ndim > 2 else q
    if q.shape[0] != 5:  # came back (horizon, Q)
        q = q.T
    return q[:, :h], [0.1, 0.25, 0.5, 0.75, 0.9]


def _fracast_forecast(m, ctx, h):
    q = np.asarray(m.forecast(np.asarray(ctx, dtype=np.float32), horizon=h))  # (h,9)
    return q.T if q.shape[0] == h else q, [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]


def _timeh2o_forecast(m, ctx, h):
    f = m.forecast(np.asarray(ctx, dtype=np.float64), horizon=h)
    q = np.asarray(f.quantiles)  # (h,9)
    return q.T if q.shape[0] == h else q, [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]


def _hirondel_forecast(m, ctx, h):
    fc = m.forecast(np.asarray(ctx, dtype=np.float32), prediction_length=h)
    return np.asarray(fc.quantiles)[0].T, list(fc.quantile_levels)  # (1,h,Q)->(Q,h)


def _bolt_forecast(m, ctx, h):
    import torch
    q = m.predict(torch.as_tensor(ctx, dtype=torch.float32)[None], prediction_length=h)
    return q[0].numpy(), list(m.quantiles)  # (B,9,h)->(9,h)


def _timessm_loader(repo):
    def load():
        return __import__("timessm").from_pretrained(repo, device="cpu")
    return load


def _ttm_forecast(m, ctx, h):
    import torch
    need = m.config.context_length  # 512
    x = np.asarray(ctx, dtype=np.float32)
    if len(x) < need:
        x = np.pad(x, (need - len(x), 0), constant_values=x[0])
    x = torch.as_tensor(x[-need:])[None, :, None]  # (1,ctx,1)
    with torch.no_grad():
        out = m(past_values=x)
    pt = out.prediction_outputs[0, :h, 0].numpy()  # point forecast
    return pt[None, :], [0.5]


def _flowstate_forecast(m, ctx, h):
    import torch
    need = min(len(ctx), 2048)
    x = torch.as_tensor(np.asarray(ctx, dtype=np.float32)[-need:])[None, :, None]
    with torch.no_grad():
        out = m(past_values=x, prediction_length=h)
    return out.quantile_outputs[0, :, :, 0].numpy(), \
        [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]  # (9,h)


def _load_moirai():
    from uni2ts.model.moirai2 import Moirai2Forecast, Moirai2Module
    mod = Moirai2Module.from_pretrained("Salesforce/moirai-2.0-R-small")
    return Moirai2Forecast(prediction_length=H, target_dim=1, feat_dynamic_real_dim=0,
                           past_feat_dynamic_real_dim=0, context_length=CTX, module=mod)


def _moirai_forecast(m, ctx, h):
    import numpy as np
    from gluonts.dataset.common import ListDataset
    from gluonts.dataset.field_names import FieldName
    pred = m.create_predictor(batch_size=8)
    ds = ListDataset([{FieldName.TARGET: np.asarray(ctx, dtype=np.float32)[-CTX:],
                       FieldName.START: "2020-01-01"}], freq="h")
    f = list(pred.predict(ds))[0]
    lv = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
    return np.stack([f.quantile(q) for q in lv])[:, :h], lv


def _load_nanoforecast():
    import nanoforecast as nf
    # checkpoint config has use_dart_norm (absent in package 0.2.0); drop unsupported keys
    orig = nf.NanoForecastConfig.__init__
    def patched(self, **kw):
        import inspect
        keep = inspect.signature(orig).parameters
        orig(self, **{k: v for k, v in kw.items() if k in keep})
    nf.NanoForecastConfig.__init__ = patched
    return nf.NanoForecast.from_pretrained("eulogik/nanoforecast-v05")


def _toto_forecast(m, ctx, h):
    import torch
    from toto.data.util.dataset import MaskedTimeseries
    s = torch.as_tensor(ctx, dtype=torch.float32)[None, None]  # (B=1,V=1,T)
    inp = MaskedTimeseries(
        series=s, padding_mask=torch.ones_like(s, dtype=torch.bool),
        id_mask=torch.zeros_like(s, dtype=torch.long),
        timestamp_seconds=torch.zeros_like(s, dtype=torch.long),
        time_interval_seconds=torch.full((1, 1), 3600, dtype=torch.long))
    fc = m.forecast(inp, prediction_length=h, num_samples=60, samples_per_batch=10)
    samples = fc.samples.numpy().reshape(-1, h)  # (S,h)
    return np.quantile(samples, [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9], axis=0), \
        [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]


MODELS = {
    "timestral_5m": (lambda: __import__("timestral").TimestralForecaster.from_pretrained(
        "mistralai/Timestral-5M", device="cpu"), _timestral_forecast),
    "chronos3_tiny": (lambda: __import__("chronos").Chronos3Pipeline.from_pretrained(
        "amazon/chronos-3-tiny", device_map="cpu"), _chronos_forecast),
    "timessm_10m": (lambda: __import__("timessm").from_pretrained(
        "IUseAMouse/timessm-10m", device="cpu"), _timessm_forecast),
    "nanoforecast_v05": (lambda: _load_nanoforecast(), _nanoforecast_forecast),
    "fracast_0": (lambda: __import__("fracast").FracastModel.from_pretrained(
        "ztxtech/fracast-0"), _fracast_forecast),
    "timeh2o_tiny": (lambda: __import__("h2ofm").TimeH2O.from_pretrained(
        "h2oai/timeh2o-v1-tiny"), _timeh2o_forecast),
    "toto_base": (lambda: __import__("toto.inference.forecaster", fromlist=["TotoForecaster"])
        .TotoForecaster(__import__("toto.model.toto", fromlist=["Toto"])
        .Toto.from_pretrained("Datadog/Toto-Open-Base-1.0").model), _toto_forecast),
    # wave 2
    "hirondel_7m": (lambda: __import__("hirondel").HirondelForecaster.from_pretrained(
        "Tncrd/Hirondel-7M", device="cpu"), _hirondel_forecast),
    "timessm_2_5m": (_timessm_loader("IUseAMouse/timessm-2.5m"), _timessm_forecast),
    "chronos_bolt_tiny": (lambda: __import__("chronos").ChronosBoltPipeline.from_pretrained(
        "amazon/chronos-bolt-tiny", device_map="cpu"), _bolt_forecast),
    "chronos_bolt_mini": (lambda: __import__("chronos").ChronosBoltPipeline.from_pretrained(
        "amazon/chronos-bolt-mini", device_map="cpu"), _bolt_forecast),
    "ttm_r2": (lambda: __import__("tsfm_public.models.tinytimemixer",
        fromlist=["TinyTimeMixerForPrediction"]).TinyTimeMixerForPrediction
        .from_pretrained("ibm-granite/granite-timeseries-ttm-r2"), _ttm_forecast),
    "flowstate_r1": (lambda: __import__("tsfm_public.models.flowstate",
        fromlist=["FlowStateForPrediction"]).FlowStateForPrediction
        .from_pretrained("ibm-granite/granite-timeseries-flowstate-r1"), _flowstate_forecast),
    "moirai2_small": (lambda: _load_moirai(), _moirai_forecast),
}


def run_model(name):
    loader, fcast = MODELS[name]
    m = loader()
    domains = load_domains()
    res = {}
    for dom, d in domains.items():
        h = 12 if dom == "retail" else H
        win = 200 if dom == "retail" else CTX
        need_ctx = max(win, CTX)
        rows = []
        for y in d["items"]:
            if len(y) < win + h:
                continue
            ctx_a, truth = y[-win - h:-h], y[-h:]
            if len(ctx_a) < need_ctx:  # pad models with fixed context (e.g. retail ctx200->512)
                ctx_a = np.pad(ctx_a, (need_ctx - len(ctx_a), 0), constant_values=ctx_a[0])
            train = np.nan_to_num(ctx_a)
            ok = ~np.isnan(truth)
            try:
                with Timer() as t:
                    q, levels = fcast(m, np.nan_to_num(ctx_a.astype(np.float64)), h)
                q = np.asarray(q)  # (Q,h)
                med = q[int(np.argmin(np.abs(np.array(levels) - 0.5)))][ok]
                lo = q[int(np.argmin(np.abs(np.array(levels) - 0.1)))][ok]
                hi = q[int(np.argmin(np.abs(np.array(levels) - 0.9)))][ok]
                rows.append({"mase": mase(truth[ok], med, train, d["season"]),
                             "picp80": picp(truth[ok], lo, hi), "lat_s": t.s})
            except Exception as e:
                rows.append({"mase": np.nan, "picp80": np.nan, "lat_s": np.nan,
                             "err": f"{type(e).__name__}: {str(e)[:80]}"})
        valid = [r for r in rows if not np.isnan(r.get("mase", np.nan))]
        res[dom] = {"n": len(valid), "n_fail": len(rows) - len(valid),
                    "mase": round(float(np.nanmean([r["mase"] for r in valid])), 4) if valid else None,
                    "mase_med": round(float(np.nanmedian([r["mase"] for r in valid])), 4) if valid else None,
                    "picp80": round(float(np.nanmean([r["picp80"] for r in valid])), 4) if valid else None,
                    "lat_s": round(float(np.nanmean([r["lat_s"] for r in valid])), 3) if valid else None,
                    "first_err": rows[0].get("err") if rows and "err" in rows[0] else None}
    res["meta"] = {"model": name, "ctx": CTX, "h": H, "protocol": "last-h, same as run_domains"}
    save_metrics("small_models", name, res)
    print(f"{name}: " + "; ".join(f"{d} mase={v['mase']}" for d, v in res.items() if d != "meta"))


if __name__ == "__main__":
    for name in (sys.argv[1:] or list(MODELS)):
        try:
            run_model(name)
        except Exception as e:
            print(f"{name}: FAILED to load/run — {type(e).__name__}: {e}")
            save_metrics("small_models", name, {"load_error": f"{type(e).__name__}: {str(e)[:200]}"})

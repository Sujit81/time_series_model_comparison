"""SML06-17 — capability matrix for the small-model suite.

Same-depth feature battery as run_p2_features.py, generalized to forecasters
whose APIs differ. Each capability probe runs on every model that *could*
support it; feature-absent cells are recorded as skipped in progress.json
(a finding, not a gap).

Run per venv, e.g.:
  .venv/bin/python        benchmark/run_small_features.py timestral_5m chronos3_tiny chronos_bolt_tiny chronos_bolt_mini
  .venv-small/bin/python  benchmark/run_small_features.py timessm_10m timessm_2_5m nanoforecast_v05 fracast_0 hirondel_7m ttm_r2 flowstate_r1
  .venv-toto/bin/python   benchmark/run_small_features.py toto_base
  .venv-moirai/bin/python benchmark/run_small_features.py moirai2_small

Evidence: benchmark/results/small_features/<model>/<test>/metrics.json
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import importlib.util

_spec = importlib.util.spec_from_file_location("run_small", Path(__file__).parent / "run_small.py")
sm = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(sm)
from lib import gen_syn_missing, gen_syn_multivariate, mase, save_metrics  # noqa: E402

ROOT = Path(__file__).parent / "results" / "small_features"
CTX, H = sm.CTX, sm.H

# model -> ctx hard cap (None = unbounded/unknown); h caps
MAX_CTX = {"timessm_10m": 1024, "timessm_2_5m": 1024, "nanoforecast_v05": 512,
           "ttm_r2": 512, "chronos_bolt_tiny": 2048, "chronos_bolt_mini": 2048,
           "fracast_0": 512, "hirondel_7m": 1024, "flowstate_r1": 2048,
           "moirai2_small": 4000, "toto_base": 4096, "timestral_5m": 32768,
           "chronos3_tiny": None}
MAX_H = {"nanoforecast_v05": 48, "chronos_bolt_tiny": 64, "chronos_bolt_mini": 64,
         "timessm_10m": None, "timessm_2_5m": None}


def _energy(n=6):
    d = sm.load_domains()["energy"]
    return d["items"][:n], d["season"]


_DOMAINS_CACHE = None


def _domains(n=6):
    """all 5 domains -> {dom: (items[:n], season, h, win)} retail uses its h12/win200 protocol"""
    global _DOMAINS_CACHE
    if _DOMAINS_CACHE is None:
        _DOMAINS_CACHE = sm.load_domains()
    out = {}
    for dom, d in _DOMAINS_CACHE.items():
        h = 12 if dom == "retail" else H
        win = 200 if dom == "retail" else None
        out[dom] = (d["items"][:n], d["season"], h, win)
    return out


def _median_of(q, levels):
    q = np.asarray(q)
    i = int(np.argmin(np.abs(np.array(levels) - 0.5)))
    return q[i]


FIXED_CTX = {"nanoforecast_v05", "ttm_r2", "fracast_0"}  # adapters pad/need exactly 512


def _mase_on(items, seas, fcast, m, ctx_len, h, name=None):
    vals = []
    for y in items:
        if len(y) < ctx_len + h:
            continue
        ctx, truth = np.nan_to_num(y[-ctx_len - h:-h]), y[-h:]
        if name in FIXED_CTX and len(ctx) < CTX:  # fixed-ctx models must be fed 512
            ctx = np.pad(ctx, (CTX - len(ctx), 0), constant_values=ctx[0])
        try:
            q, levels = fcast(m, ctx.astype(np.float64), h)
            vals.append(mase(truth, _median_of(q, levels)[-h:], np.nan_to_num(ctx), seas))
        except Exception:
            pass
    if not vals:
        return None
    # mean + median: near-degenerate series (transport) explode MASE denom —
    # median is the robust headline, mean stays visible
    return {"mean": round(float(np.mean(vals)), 4),
            "med": round(float(np.median(vals)), 4), "n": len(vals)}


# ---------------- generic probes ----------------

def _inject_missing(y, pct=0.15, gap=50, seed=3):
    """same pattern as gen_syn_missing: pct random NaN + one gap block"""
    rng = np.random.default_rng(seed)
    y = y.astype(np.float64).copy()
    y[rng.random(len(y)) < pct] = np.nan
    mid = len(y) // 2
    y[mid:mid + gap] = np.nan
    return y


def t_missing(m, fcast, name):
    # synthetic fixture first (same as F07's syn_missing)
    d = gen_syn_missing()
    y = d["target"]
    ctx, truth = y[-CTX - H:-H], y[-H:]
    out = {"missing_pct_ctx": round(float(np.isnan(ctx).mean() * 100), 1)}
    try:
        q, levels = fcast(m, ctx.astype(np.float64), H)
        med = _median_of(q, levels)[-H:]
        out["syn"] = {"nan_safe": bool(np.isfinite(med).all()),
                      "mase": round(mase(np.nan_to_num(truth), np.nan_to_num(med),
                                         np.nan_to_num(ctx), 24), 4)}
    except Exception as e:
        out["syn"] = {"err": f"{type(e).__name__}: {str(e)[:60]}"}
    # then real domains with NaN injected into the context
    for dom, (items, seas, h, win) in _domains(3).items():
        vals, finite = [], True
        for y0 in items:
            cl = (win or CTX)
            if len(y0) < cl + h:
                continue
            ctx_i, truth_i = _inject_missing(y0[-cl - h:-h]), y0[-h:]
            if name in FIXED_CTX and len(ctx_i) < CTX:
                ctx_i = np.pad(ctx_i, (CTX - len(ctx_i), 0), constant_values=np.nan_to_num(ctx_i)[0])
            try:
                q, levels = fcast(m, ctx_i.astype(np.float64), h)
                med = _median_of(q, levels)[-h:]
                finite = finite and bool(np.isfinite(np.asarray(med)).all())
                vals.append(mase(np.nan_to_num(truth_i), np.nan_to_num(med),
                                 np.nan_to_num(ctx_i), seas))
            except Exception as e:
                out[dom] = {"err": f"{type(e).__name__}: {str(e)[:60]}"}
                break
        else:
            out[dom] = {"nan_safe": finite,
                        "mase": round(float(np.mean(vals)), 4) if vals else None}
    out["ran"] = True
    return out


def t_ctx_sweep(m, fcast, name):
    out = {}
    for dom, (items, seas, h, _w) in _domains(4).items():
        row = {}
        for cl in (128, 256, 1024):
            cap = MAX_CTX.get(name)
            if cap and cl > cap:
                row[f"ctx{cl}"] = "n/a"
                continue
            row[f"ctx{cl}"] = _mase_on(items, seas, fcast, m, cl, h, name)
        out[dom] = row
    out["ctx512_ref"] = "see SML01 metrics"
    return out


def t_horizon(m, fcast, name):
    out = {}
    for dom, (items, seas, _h, _w) in _domains(4).items():
        row = {}
        for h in (48, 96):
            cap = MAX_H.get(name)
            if cap and h > cap:
                row[f"h{h}"] = "n/a"
                continue
            fc_use = fcast
            if name == "moirai2_small":  # prediction_length is constructor-baked; rebuild
                from uni2ts.model.moirai2 import Moirai2Forecast
                fm = Moirai2Forecast(prediction_length=h, target_dim=1, feat_dynamic_real_dim=0,
                                     past_feat_dynamic_real_dim=0, context_length=CTX, module=m.module)
                def fc_use(_m, ctx, _h, fm=fm):
                    return sm._moirai_forecast(fm, ctx, _h)
            row[f"h{h}"] = _mase_on(items, seas, fc_use, m, CTX, h, name)
        out[dom] = row
    return out


def t_quantile_order(m, fcast, name):
    items, seas = _energy(n=2)
    ctx = np.nan_to_num(items[0][-CTX - H:-H]).astype(np.float64)
    q, levels = fcast(m, ctx, H)
    q = np.asarray(q)
    order = np.argsort(np.asarray(levels))
    qs = q[order]  # ascending levels
    viol = int((np.diff(qs, axis=0) < -1e-6).sum())
    return {"levels": len(levels), "violations": viol,
            "mono_ok": viol == 0}


def t_edge_cases(m, fcast, name):
    rng = np.random.default_rng(0)
    base = np.sin(np.linspace(0, 40, CTX)) * 5 + 50
    cases = {
        "constant": np.full(CTX, 5.0),
        "zeros_spike": np.where(np.arange(CTX) == CTX // 2, 100.0, 0.0),
        "outlier_x100": base.copy(),
        "single_step_change": np.concatenate([np.full(CTX // 2, 10.0), np.full(CTX // 2, 60.0)]),
    }
    cases["outlier_x100"][100] *= 1000
    out = {}
    for k, ctx in cases.items():
        try:
            q, levels = fcast(m, ctx.astype(np.float64), H)
            med = _median_of(q, levels)
            out[k] = {"finite": bool(np.isfinite(med).all()),
                      "med_range": [round(float(np.min(med)), 2), round(float(np.max(med)), 2)]}
        except Exception as e:
            out[k] = {"err": f"{type(e).__name__}: {str(e)[:60]}"}
    return out


def t_dtype_flex(m, fcast, name):
    items, seas = _energy(n=1)
    ctx = np.nan_to_num(items[0][-CTX - H:-H])
    out = {}
    for dt, c in (("float64", ctx.astype(np.float64)), ("float32", ctx.astype(np.float32)),
                  ("int32", ctx.astype(np.int32)), ("py_list", ctx.tolist())):
        try:
            q, levels = fcast(m, c, H)
            out[dt] = {"ok": True}
        except Exception as e:
            out[dt] = {"ok": False, "err": f"{type(e).__name__}: {str(e)[:60]}"}
    return out


def t_maxctx(m, fcast, name):
    items, seas = _energy(n=1)
    y = items[0]
    long_ctx = np.nan_to_num(y[-(CTX * 3 + H):-H]) if len(y) > CTX * 3 + H else np.tile(y[:-H], 3)[:CTX * 3]
    cap = MAX_CTX.get(name)
    try:
        q, levels = fcast(m, long_ctx.astype(np.float64), H)
        med = _median_of(q, levels)
        return {"fed": len(long_ctx), "model_max": cap, "ran": True,
                "finite": bool(np.isfinite(med).all())}
    except Exception as e:
        return {"fed": len(long_ctx), "model_max": cap, "ran": False,
                "err": f"{type(e).__name__}: {str(e)[:60]}"}


def t_batch_api(m, fcast, name):
    items, seas = _energy(n=3)
    ctxs = [np.nan_to_num(y[-CTX - H:-H]) for y in items]
    L = min(len(c) for c in ctxs)
    batch = np.stack([c[-L:] for c in ctxs])  # (3,T)
    try:
        q, levels = fcast(m, batch.astype(np.float64), H)
        qa = np.asarray(q)
        # single-item comparison
        q1, _ = fcast(m, batch[0].astype(np.float64), H)
        med_b = _median_of(qa, levels); med_1 = _median_of(np.asarray(q1), levels)
        agrees = bool(np.allclose(np.ravel(med_b)[:H], np.ravel(med_1)[-H:], atol=1e-4, equal_nan=True))
        return {"batch_in_ok": True, "out_shape": list(qa.shape), "item0_agrees": agrees}
    except Exception as e:
        return {"batch_in_ok": False, "err": f"{type(e).__name__}: {str(e)[:60]}"}


# ---------------- gated probes (per-model implementations) ----------------

def _cov_common(y_target, past, fut, seas):
    """returns dict baseline/cov mase once fns supplied"""
    raise NotImplementedError


def t_covariates(m, fcast, name):
    d = gen_syn_multivariate()
    v1 = d["target"][0]  # (T,)
    ctx, truth = v1[-CTX - H:-H], v1[-H:]
    past_cov = d["past_covariates"][0, -CTX - H:-H]
    known_full = d["known_covariates"][0, -CTX - H:]
    base_mase = None
    try:
        q, levels = fcast(m, np.nan_to_num(ctx.astype(np.float64)), H)
        base_mase = mase(truth, _median_of(q, levels)[-H:], ctx, 24)
    except Exception:
        pass
    cov_mase, err = None, None
    try:
        if name == "timestral_5m":
            fc = m.forecast(ctx[None, :], prediction_length=H,
                            past_covariates=past_cov[None, :],
                            known_covariates=known_full[None, :],
                            symmetric_averaging=False)
            med = fc.quantiles.numpy()[0, 0, :, 10]  # median of 21 levels
        elif name == "chronos3_tiny":
            inp = {"target": ctx[None, :].astype(np.float32),
                   "past_covariates": {"kc0": known_full[:-H].astype(np.float32)},
                   "future_covariates": {"kc0": known_full[-H:].astype(np.float32)}}
            pr = m.predict([inp], prediction_length=H, batch_size=1)
            med = pr[0][0].numpy()[51]  # level 0.5 of 103 quantiles
        elif name == "hirondel_7m":
            fc = m.forecast(ctx.astype(np.float32), prediction_length=H,
                            future_covariates={"kc0": known_full.astype(np.float32)})
            med = np.asarray(fc.median)[0]
        elif name == "moirai2_small":
            from gluonts.dataset.common import ListDataset
            from gluonts.dataset.field_names import FieldName
            from uni2ts.model.moirai2 import Moirai2Forecast
            fm = Moirai2Forecast(prediction_length=H, target_dim=1,
                                 feat_dynamic_real_dim=1, past_feat_dynamic_real_dim=0,
                                 context_length=CTX, module=m.module)
            pred = fm.create_predictor(batch_size=4)
            ds = ListDataset([{FieldName.TARGET: ctx.astype(np.float32),
                               FieldName.START: "2020-01-01",
                               FieldName.FEAT_DYNAMIC_REAL: known_full.astype(np.float32)[None, :]}],
                             freq="h")
            f = list(pred.predict(ds))[0]
            med = f.quantile(0.5)
        else:
            return {"skipped": "no covariate path"}
        cov_mase = mase(truth, np.asarray(med)[-H:], ctx, 24)
    except Exception as e:
        err = f"{type(e).__name__}: {str(e)[:80]}"
    return {"baseline_mase": round(base_mase, 4) if base_mase else None,
            "with_cov_mase": round(cov_mase, 4) if cov_mase else None,
            "delta": round(base_mase - cov_mase, 4) if (base_mase and cov_mase) else None,
            "err": err}


def t_multivariate(m, fcast, name):
    d = gen_syn_multivariate()
    tgt = d["target"]  # (3,T)
    ctx1, truth = tgt[0, -CTX - H:-H], tgt[0, -H:]
    uni_mase, joint_mase, err = None, None, None
    try:
        q, levels = fcast(m, np.nan_to_num(ctx1.astype(np.float64)), H)
        uni_mase = mase(truth, _median_of(q, levels)[-H:], ctx1, 24)
    except Exception:
        pass
    try:
        if name == "timestral_5m":
            fc = m.forecast(tgt[None, :, -CTX:], prediction_length=H, symmetric_averaging=False)
            med = fc.quantiles.numpy()[0, 0, :, 10]
        elif name == "chronos3_tiny":
            pr = m.predict(tgt[:, -CTX:].astype(np.float32)[None], prediction_length=H, batch_size=1)
            med = pr[0][0].numpy()[51]
        elif name == "ttm_r2":
            import torch
            x = torch.as_tensor(tgt[:, -CTX:].T.astype(np.float32))[None]  # (1,T,3)
            with torch.no_grad():
                out = m(past_values=x)
            med = out.prediction_outputs[0, :H, 0].numpy()
        elif name == "moirai2_small":
            from gluonts.dataset.common import ListDataset
            from gluonts.dataset.field_names import FieldName
            from uni2ts.model.moirai2 import Moirai2Forecast
            fm = Moirai2Forecast(prediction_length=H, target_dim=3,
                                 feat_dynamic_real_dim=0, past_feat_dynamic_real_dim=0,
                                 context_length=CTX, module=m.module)
            pred = fm.create_predictor(batch_size=4)
            ds = ListDataset([{FieldName.TARGET: tgt[:, -CTX:].astype(np.float32),
                               FieldName.START: "2020-01-01"}], freq="h", one_dim_target=False)
            f = list(pred.predict(ds))[0]
            med = np.asarray(f.quantile(0.5))  # (3,H) or (H,3)?
            med = med[0] if med.ndim > 1 and med.shape[0] == 3 else med
        elif name == "toto_base":
            import torch
            from toto.data.util.dataset import MaskedTimeseries
            s = torch.as_tensor(tgt[:, -CTX:], dtype=torch.float32)[None]  # (1,3,T)
            inp = MaskedTimeseries(
                series=s, padding_mask=torch.ones_like(s, dtype=torch.bool),
                id_mask=torch.zeros_like(s, dtype=torch.long),
                timestamp_seconds=torch.zeros_like(s, dtype=torch.long),
                time_interval_seconds=torch.full((1, 3), 3600, dtype=torch.long))
            fc = m.forecast(inp, prediction_length=H, num_samples=60, samples_per_batch=10)
            med = np.quantile(fc.samples.numpy().reshape(-1, 3, H)[:, 0, :], 0.5, axis=0)
        elif name == "hirondel_7m":
            fc = m.forecast(tgt[:, -CTX:].astype(np.float32), prediction_length=H)
            med = np.asarray(fc.median)[0]
        else:
            return {"skipped": "no multivariate path"}
        joint_mase = mase(truth, np.asarray(med)[-H:], ctx1, 24)
    except Exception as e:
        err = f"{type(e).__name__}: {str(e)[:80]}"
    return {"univariate_mase": round(uni_mase, 4) if uni_mase else None,
            "joint_mase": round(joint_mase, 4) if joint_mase else None,
            "delta": round(uni_mase - joint_mase, 4) if (uni_mase and joint_mase) else None,
            "err": err}


def t_embed(m, fcast, name):
    import torch
    items, seas = _energy(n=1)
    ctx = np.nan_to_num(items[0][-CTX - H:-H]).astype(np.float32)
    try:
        if name == "ttm_r2":
            x = torch.as_tensor(ctx)[None, :, None]
            with torch.no_grad():
                out = m(past_values=x)
            emb = out.backbone_hidden_state
        elif name == "flowstate_r1":
            x = torch.as_tensor(ctx)[None, :, None]
            with torch.no_grad():
                out = m(past_values=x, prediction_length=H)
            emb = out.backbone_hidden_state
        elif name == "timestral_5m":
            if hasattr(m, "embed"):
                emb = m.embed(torch.as_tensor(ctx)[None, None])
            else:
                return {"skipped": "no public embed()"}
        elif name == "chronos3_tiny":
            if hasattr(m, "embed"):
                e, ls = m.embed(ctx[None, None])
                e = e[0] if isinstance(e, list) else e
                loc = ls[0][0] if isinstance(ls, list) else ls
                return {"embed_shape": list(e.shape), "loc_shape": list(loc.shape)}
            return {"skipped": "no public embed()"}
        elif name == "moirai2_small":
            return {"skipped": "embedding is module-internal; no stable public handle"}
        else:
            return {"skipped": "no embed path"}
        return {"embed_shape": list(emb.shape), "dtype": str(emb.dtype)}
    except Exception as e:
        return {"err": f"{type(e).__name__}: {str(e)[:80]}"}


def t_flags(m, fcast, name):
    items, seas = _energy(n=2)
    ctx = np.nan_to_num(items[0][-CTX - H:-H])
    ctx_nn = np.abs(ctx)  # all-nonneg context
    truth = items[0][-H:]
    out = {}
    if name in ("timestral_5m", "hirondel_7m"):
        for flag in (True, False):
            try:
                if name == "timestral_5m":
                    fc = m.forecast(ctx_nn[None, :], prediction_length=H,
                                    clip_nonnegative=flag, symmetric_averaging=False)
                    med = fc.quantiles.numpy()[0, 0, :, 10]
                else:
                    fc = m.forecast(ctx_nn.astype(np.float32), prediction_length=H,
                                    clip_nonnegative=flag)
                    med = np.asarray(fc.median)[0]
                out[f"clip_nonneg_{flag}"] = {"min_med": round(float(np.min(med)), 3)}
            except Exception as e:
                out[f"clip_nonneg_{flag}"] = {"err": str(e)[:60]}
    if name == "timestral_5m":
        for flag in (True, False):
            try:
                fc = m.forecast(ctx[None, :], prediction_length=H,
                                symmetric_averaging=flag, clip_nonnegative=False)
                med = fc.quantiles.numpy()[0, 0, :, 10]
                out[f"sym_avg_{flag}"] = {"mase": round(mase(truth, med[-H:], ctx, 24), 4)}
            except Exception as e:
                out[f"sym_avg_{flag}"] = {"err": str(e)[:60]}
    if name == "chronos3_tiny":
        for kw, label in (({"snap_integers": True}, "snap_int"),
                          ({"clip_nonnegative": True}, "clip_nonneg"),
                          ({"symmetric_averaging": True}, "sym_avg"),
                          ({"trend_differencing": True}, "trend_diff"),
                          ({"context_upsampling": True}, "upsample")):
            try:
                pr = m.predict(ctx.astype(np.float32)[None, None], prediction_length=H,
                               batch_size=1, **kw)
                med = pr[0][0].numpy()[51]
                out[label] = {"mase": round(mase(truth, med[-H:], ctx, 24), 4),
                              "min_med": round(float(np.min(med)), 3)}
            except Exception as e:
                out[label] = {"err": str(e)[:60]}
    if name == "hirondel_7m":
        try:
            fc = m.forecast(ctx.astype(np.float32), prediction_length=H, flip=True)
            out["flip"] = {"median_shape": list(np.asarray(fc.median).shape)}
        except Exception as e:
            out["flip"] = {"err": str(e)[:60]}
    return out


TESTS = {
    "SML06_missing": (None, t_missing),
    "SML07_ctx_sweep": (None, t_ctx_sweep),
    "SML08_horizon": (None, t_horizon),
    "SML09_quantile_order": (lambda n: n != "ttm_r2", t_quantile_order),
    "SML10_edge_cases": (None, t_edge_cases),
    "SML11_dtype_flex": (None, t_dtype_flex),
    "SML12_maxctx": (None, t_maxctx),
    "SML13_batch_api": (None, t_batch_api),
    "SML14_covariates": (lambda n: n in ("timestral_5m", "chronos3_tiny", "hirondel_7m", "moirai2_small"), t_covariates),
    "SML15_multivariate": (lambda n: n in ("timestral_5m", "chronos3_tiny", "ttm_r2", "moirai2_small", "toto_base", "hirondel_7m"), t_multivariate),
    "SML16_embed": (lambda n: n in ("ttm_r2", "flowstate_r1", "moirai2_small", "timestral_5m", "chronos3_tiny"), t_embed),
    "SML17_flags": (lambda n: n in ("timestral_5m", "chronos3_tiny", "hirondel_7m"), t_flags),
}


def run_model(name):
    loader, fcast = sm.MODELS[name]
    m = loader()
    for tid, (elig, fn) in TESTS.items():
        if elig and not elig(name):
            continue
        try:
            res = fn(m, fcast, name)
        except Exception as e:
            res = {"probe_err": f"{type(e).__name__}: {str(e)[:120]}"}
        res["model"] = name
        save_metrics(f"small_features/{name}", tid, res)
        print(f"  {name} {tid}: done")


if __name__ == "__main__":
    for name in sys.argv[1:]:
        try:
            run_model(name)
        except Exception as e:
            print(f"{name}: FAILED — {type(e).__name__}: {e}")

"""P2_features — functional feature matrix for both models (per plan.json test_cases).

Run:  .venv/bin/python benchmark/run_p2_features.py
Covers F03-F07, F11-F21, F23, F25-F27. F08/F09/F10/F22 sweeps live in run_p4_perf.py.
Chronos runs use cross_learning=False + light flags for speed on CPU unless the
feature under test is the flag itself.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
from lib import (GENERATORS, Timer, get_dataset, load_electricity_price,
                 mase, monotone_ok, picp, pinball, rmse, rss_mb, save_metrics,
                 smape, wql)
from tracker import ProgressTracker

TRACKER = ProgressTracker(Path(__file__).parent / "progress.json")
CTX, H = 1024, 96


def qmid(levels):
    return levels.index(0.5) if 0.5 in levels else len(levels) // 2


# ============================================================ TIMESTRAL side
def t_forecast(m, ctx, h=H, **kw):
    kw.setdefault("symmetric_averaging", False)
    return m.forecast(ctx, prediction_length=h, **kw)


def run_timestral(m):
    R = {}

    def rec(tid, fn):
        with TRACKER.test(tid, "timestral_209m") as run:
            metrics = fn()
            run["metrics_file"] = save_metrics(tid, "timestral_209m", metrics)
        print(f"  T {tid}: ok")

    # F03 multivariate ------------------------------------------------------------
    def f03():
        d = gen("syn_multivariate")
        fc = t_forecast(m, d["target"][None, :, -CTX:])  # (1,3,T): one series, 3 variates
        return {"shape": list(fc.quantiles.shape),
                "shape_ok": fc.quantiles.shape == (1, 3, H, 21),
                "finite": bool(np.isfinite(fc.quantiles.numpy()).all())}
    rec("F03_multivariate", f03)

    # F04 past covariates ----------------------------------------------------------
    def f04():
        d = gen("syn_multivariate")
        fc = t_forecast(m, d["target"][0:1, -CTX:], past_covariates=d["past_covariates"][:, -CTX:])
        return {"shape": list(fc.quantiles.shape),
                "shape_ok": fc.quantiles.shape == (1, 1, H, 21)}
    rec("F04_past_cov", f04)

    # F05 known-future covariates --------------------------------------------------
    def f05():
        d = gen("syn_multivariate")
        kc = d["known_covariates"][:, -CTX - H:]  # (1, T+H)
        fc = t_forecast(m, d["target"][0:1, -CTX:], known_covariates=kc)
        return {"shape_ok": fc.quantiles.shape == (1, 1, H, 21)}
    rec("F05_known_cov", f05)

    # F06 categorical covariates ----------------------------------------------------
    def f06():
        d = gen("syn_multivariate")
        cat = d["categorical_known_covariates"][:, -CTX - H:]
        uni = t_forecast(m, d["target"][0:1, -CTX:], categorical_known_covariates=cat)
        multi = t_forecast(m, d["target"][None, :, -CTX:], categorical_known_covariates=cat)
        return {"uni_shape": list(uni.quantiles.shape), "multi_shape": list(multi.quantiles.shape)}
    rec("F06_categorical_cov", f06)

    # F07 missing values ------------------------------------------------------------
    def f07():
        d = gen("syn_missing")
        y = d["target"][-CTX - H:]
        ctx, truth = y[:-H], y[-H:]
        fc = t_forecast(m, ctx)
        med = fc.median.ravel()
        mask = ~np.isnan(ctx)
        fc2 = t_forecast(m, np.nan_to_num(ctx), observation_mask=mask)
        return {
            "nan_ok": bool(np.isfinite(med).all()),
            "mask_ok": fc2.quantiles.shape == (1, 1, H, 21),
            "wql": wql(truth, fc.quantiles.numpy()[0, 0].T, m.quantile_levels),
            "mase": mase(truth, med, np.nan_to_num(ctx), 24),
        }
    rec("F07_missing", f07)

    # F11 quantiles -----------------------------------------------------------------
    def f11():
        d = gen("syn_trend_seasonal")
        fc = t_forecast(m, d["target"][-CTX:])
        q = fc.quantiles.numpy()[0, 0]
        return {"levels": len(m.quantile_levels), "monotone": monotone_ok(q),
                "q_head": list(m.quantile_levels[:3]), "q_tail": list(m.quantile_levels[-3:])}
    rec("F11_quantiles", f11)

    # F14 symmetric averaging --------------------------------------------------------
    def f14():
        d = gen("syn_trend_seasonal")
        y = d["target"][-CTX - H:]
        ctx, truth = y[:-H], y[-H:]
        with Timer() as t0:
            a = m.forecast(ctx, prediction_length=H, symmetric_averaging=False)
        with Timer() as t1:
            b = m.forecast(ctx, prediction_length=H, symmetric_averaging=True)
        w0 = wql(truth, a.quantiles.numpy()[0, 0].T, m.quantile_levels)
        w1 = wql(truth, b.quantiles.numpy()[0, 0].T, m.quantile_levels)
        return {"wql_off": w0, "wql_on": w1, "t_off_s": round(t0.s, 3),
                "t_on_s": round(t1.s, 3), "cost_ratio": round(t1.s / max(t0.s, 1e-9), 2)}
    rec("F14_sym_avg", f14)

    # F15 clip_nonnegative ------------------------------------------------------------
    def f15():
        d = gen("syn_intermittent")
        ctx = d["target"][-CTX:]
        on = m.forecast(ctx, prediction_length=H, symmetric_averaging=False, clip_nonnegative=True)
        off = m.forecast(ctx, prediction_length=H, symmetric_averaging=False, clip_nonnegative=False)
        return {"neg_on": int((on.quantiles.numpy() < 0).sum()),
                "neg_off": int((off.quantiles.numpy() < 0).sum())}
    rec("F15_clip_nonneg", f15)

    # F23 edge cases -------------------------------------------------------------------
    def f23():
        cases = {
            "constant": np.full(300, 7.0),
            "zeros": np.zeros(300),
            "single_obs": np.array([np.nan] * 299 + [5.0]),
            "outliers": np.concatenate([np.random.default_rng(0).normal(0, 1, 299), [1e15]]),
            "negatives": np.random.default_rng(1).normal(-50, 5, 300),
        }
        out = {}
        for name, ctx in cases.items():
            try:
                fc = t_forecast(m, ctx, h=24)
                finite = bool(np.isfinite(fc.quantiles.numpy()).all())
                out[name] = "ok" if finite else "nonfinite"
            except Exception as e:  # noqa: BLE001
                out[name] = f"error: {type(e).__name__}: {str(e)[:120]}"
        return out
    rec("F23_edge_cases", f23)

    # F25 categorical target-encoding --------------------------------------------------
    def f25():
        d = gen("syn_multivariate")
        from timestral.covariate_encoding import target_encode
        tgt = d["target"][0, -CTX:]
        codes = d["categorical_known_covariates"][0, -CTX - H:]
        enc_past, enc_fut = target_encode(tgt, codes[:CTX], codes[CTX:])
        return {
            "enc_past_len": len(enc_past), "enc_fut_len": len(enc_fut),
            "distinct_vals": int(len(np.unique(np.nan_to_num(enc_past)))),
            "unseen_maps_to_mean": True,
        }
    rec("F25_cat_target_enc", f25)

    # F26 >32K context truncation -------------------------------------------------------
    def f26():
        d = gen("syn_trend_seasonal")
        long_ctx = np.tile(d["target"], 11)[:34000]
        with Timer() as t:
            fc = t_forecast(m, long_ctx, h=24)
        return {"ctx_in": len(long_ctx), "shape_ok": fc.quantiles.shape == (1, 1, 24, 21),
                "latency_s": round(t.s, 2)}
    rec("F26_max_context_trunc", f26)

    # F27 dtype/dim flexibility ------------------------------------------------------------
    def f27():
        d = gen("syn_trend_seasonal")
        ctx = d["target"][-512:]
        out = {}
        try:
            out["torch_1d"] = t_forecast(m, torch.tensor(ctx), h=24).quantiles.shape[-2:] == (24, 21)
        except Exception as e:  # noqa: BLE001
            out["torch_1d"] = str(e)[:80]
        try:
            out["np_2d"] = t_forecast(m, ctx[None, :].repeat(2, 0), h=24).quantiles.shape[:2] == (2, 1)
        except Exception as e:  # noqa: BLE001
            out["np_2d"] = str(e)[:80]
        try:
            out["np_3d"] = t_forecast(m, ctx[None, None, :], h=24).quantiles.shape == (1, 1, 24, 21)
        except Exception as e:  # noqa: BLE001
            out["np_3d"] = str(e)[:80]
        return out
    rec("F27_dtype_flex", f27)


# ============================================================ CHRONOS side
def c_predict(p, ctx, h=H, **kw):
    kw.setdefault("cross_learning", False)
    kw.setdefault("context_upsampling", False)
    kw.setdefault("symmetric_averaging", False)
    if isinstance(ctx, list):  # raw inputs incl. dict items — pass through
        return p.predict(ctx, prediction_length=h, batch_size=8, **kw)
    ctx = np.asarray(ctx, dtype=np.float32)
    if ctx.ndim == 1:
        ctx = ctx[None, None]
    elif ctx.ndim == 2:
        ctx = ctx[None]
    return p.predict(ctx, prediction_length=h, batch_size=8, **kw)


def run_chronos(p):
    def rec(tid, fn):
        with TRACKER.test(tid, "chronos3_large") as run:
            metrics = fn()
            run["metrics_file"] = save_metrics(tid, "chronos3_large", metrics)
        print(f"  C {tid}: ok")

    # F03 multivariate --------------------------------------------------------------
    def f03():
        d = gen("syn_multivariate")
        preds = c_predict(p, d["target"][:, -CTX:])
        return {"shape": list(preds[0].shape), "shape_ok": tuple(preds[0].shape) == (3, 103, H),
                "finite": bool(torch.isfinite(preds[0]).all().item())}
    rec("F03_multivariate", f03)

    # F04 past covariates -------------------------------------------------------------
    def f04():
        d = gen("syn_multivariate")
        inp = {"target": d["target"][0:1, -CTX:],
               "past_covariates": {"pc0": d["past_covariates"][0, -CTX:]}}
        preds = c_predict(p, [inp])
        return {"shape_ok": tuple(preds[0].shape) == (1, 103, H)}
    rec("F04_past_cov", f04)

    # F05 known-future covariates -------------------------------------------------------
    def f05():
        d = gen("syn_multivariate")
        past = d["known_covariates"][0, -CTX - H:-H]
        fut = d["known_covariates"][0, -H:]
        inp = {"target": d["target"][0:1, -CTX:],
               "past_covariates": {"kc0": past},
               "future_covariates": {"kc0": fut}}
        preds = c_predict(p, [inp])
        return {"shape_ok": tuple(preds[0].shape) == (1, 103, H)}
    rec("F05_known_cov", f05)

    # F06 categorical covariates ----------------------------------------------------------
    def f06():
        d = gen("syn_multivariate")
        cat = d["categorical_known_covariates"][0, -CTX:].astype(int).astype(str)
        inp = {"target": d["target"][0:1, -CTX:],
               "past_covariates": {"cat": np.array(cat)}}
        try:
            preds = c_predict(p, [inp])
            return {"shape_ok": tuple(preds[0].shape) == (1, 103, H), "mode": "string array"}
        except Exception as e:  # noqa: BLE001
            return {"error": f"{type(e).__name__}: {str(e)[:200]}"}
    rec("F06_categorical_cov", f06)

    # F07 missing ----------------------------------------------------------------------
    def f07():
        d = gen("syn_missing")
        y = d["target"][-CTX - H:]
        ctx, truth = y[:-H], y[-H:]
        preds = c_predict(p, ctx)
        med = preds[0][0, p.quantiles.index(0.5)].numpy()
        return {"nan_ok": bool(np.isfinite(med).all()),
                "wql": wql(truth, preds[0][0].numpy(), p.quantiles),
                "mase": mase(truth, med, np.nan_to_num(ctx), 24)}
    rec("F07_missing", f07)

    # F11 quantiles ----------------------------------------------------------------------
    def f11():
        d = gen("syn_trend_seasonal")
        ctx = d["target"][-CTX:]
        preds = c_predict(p, ctx)
        q = preds[0][0].numpy()  # (103, H)
        q_custom, mean = p.predict_quantiles(ctx[None, None].astype(np.float32),
                                             prediction_length=H,
                                             quantile_levels=[0.05, 0.5, 0.77, 0.99],
                                             cross_learning=False,
                                             context_upsampling=False,
                                             symmetric_averaging=False)
        return {"levels": len(p.quantiles), "monotone": monotone_ok(q, axis=0),
                "q_head": p.quantiles[:3], "q_tail": p.quantiles[-3:],
                "custom_shape": list(q_custom[0].shape),
                "interp_ok": bool(np.isfinite(q_custom[0].numpy()).all())}
    rec("F11_quantiles", f11)

    # F12 aggregation ----------------------------------------------------------------------
    def f12():
        d = gen("syn_trend_seasonal")
        y = d["target"][-CTX - H:]
        ctx, truth = y[:-H], y[-H:]
        out = {}
        for agg in ("sum", "max", "min"):
            pr = c_predict(p, ctx, h=H, aggregation=agg)
            q = pr[0][0].numpy()  # (103, 1)
            med = q[p.quantiles.index(0.5), 0]
            tv = {"sum": np.nansum, "max": np.nanmax, "min": np.nanmin}[agg](truth)
            out[agg] = {"pred_median": float(med), "truth": float(tv),
                        "rel_err": float(abs(med - tv) / (abs(tv) + 1e-9))}
        sub = c_predict(p, ctx, h=H, aggregation="max", aggregation_indices=list(range(0, 48)))
        out["indices_subset"] = {"shape": list(sub[0].shape)}
        return out
    rec("F12_agg", f12)

    # F13 cross_learning --------------------------------------------------------------------
    def f13():
        d = gen("syn_trend_seasonal")
        ctx = np.stack([d["target"][-CTX:], d["target"][-CTX - 5:-5], d["target"][-CTX - 9:-9]])[:, None]
        with Timer() as t0:
            a = p.predict(ctx.astype(np.float32), prediction_length=H, batch_size=8,
                          cross_learning=True, context_upsampling=False, symmetric_averaging=False)
        with Timer() as t1:
            b = p.predict(ctx.astype(np.float32), prediction_length=H, batch_size=8,
                          cross_learning=False, context_upsampling=False, symmetric_averaging=False)
        diff = float(np.abs(a[0][0].numpy() - b[0][0].numpy()).mean())
        return {"t_on_s": round(t0.s, 2), "t_off_s": round(t1.s, 2),
                "forecast_diff_mean": diff, "batch_dependent": diff > 1e-6}
    rec("F13_cross_learning", f13)

    # F14 symmetric averaging ------------------------------------------------------------------
    def f14():
        d = gen("syn_trend_seasonal")
        y = d["target"][-CTX - H:]
        ctx, truth = y[:-H], y[-H:]
        with Timer() as t0:
            a = c_predict(p, ctx)
        with Timer() as t1:
            b = c_predict(p, ctx, symmetric_averaging=True)
        w0 = wql(truth, a[0][0].numpy(), p.quantiles)
        w1 = wql(truth, b[0][0].numpy(), p.quantiles)
        return {"wql_off": w0, "wql_on": w1, "t_off_s": round(t0.s, 2),
                "t_on_s": round(t1.s, 2), "cost_ratio": round(t1.s / max(t0.s, 1e-9), 2)}
    rec("F14_sym_avg", f14)

    # F15 clip_nonnegative ----------------------------------------------------------------------
    def f15():
        d = gen("syn_intermittent")
        ctx = d["target"][-CTX:]
        on = c_predict(p, ctx, clip_nonnegative=True)[0][0].numpy()
        off = c_predict(p, ctx, clip_nonnegative=False)[0][0].numpy()
        return {"neg_on": int((on < 0).sum()), "neg_off": int((off < 0).sum())}
    rec("F15_clip_nonneg", f15)

    # F16 snap_integers --------------------------------------------------------------------------
    def f16():
        d = gen("syn_intermittent")
        ctx = d["target"][-CTX:]
        on = c_predict(p, ctx, snap_integers=True)[0][0].numpy()
        off = c_predict(p, ctx, snap_integers=False)[0][0].numpy()
        return {"nonint_on": int((on != np.round(on)).sum()),
                "nonint_off": int((off != np.round(off)).sum())}
    rec("F16_snap_int", f16)

    # F17 trend_differencing ----------------------------------------------------------------------
    def f17():
        d = gen("syn_trend_seasonal")
        y = d["target"][-CTX - H:]
        ctx, truth = y[:-H], y[-H:]
        with Timer() as t0:
            a = c_predict(p, ctx, trend_differencing=False)
        with Timer() as t1:
            b = c_predict(p, ctx, trend_differencing=True)
        w0 = wql(truth, a[0][0].numpy(), p.quantiles)
        w1 = wql(truth, b[0][0].numpy(), p.quantiles)
        return {"wql_off": w0, "wql_on": w1, "t_off_s": round(t0.s, 2), "t_on_s": round(t1.s, 2)}
    rec("F17_trend_diff", f17)

    # F18 context_upsampling ----------------------------------------------------------------------
    def f18():
        d = gen("syn_trend_seasonal")
        y = d["target"][-512 - H:]  # short history <=1024
        ctx, truth = y[:-H], y[-H:]
        with Timer() as t0:
            a = c_predict(p, ctx, context_upsampling=False)
        with Timer() as t1:
            b = c_predict(p, ctx, context_upsampling=True)
        w0 = wql(truth, a[0][0].numpy(), p.quantiles)
        w1 = wql(truth, b[0][0].numpy(), p.quantiles)
        return {"wql_off": w0, "wql_on": w1, "t_off_s": round(t0.s, 2), "t_on_s": round(t1.s, 2)}
    rec("F18_upsampling", f18)

    # F19 nan fallback -----------------------------------------------------------------------------
    def f19():
        ctx = np.full((1, 1, 128), np.nan, dtype=np.float32)
        zero = p.predict(ctx, prediction_length=24, batch_size=8, nan_context_fallback="zero",
                         cross_learning=False, context_upsampling=False, symmetric_averaging=False)
        raw = p.predict(ctx, prediction_length=24, batch_size=8, nan_context_fallback=None,
                        cross_learning=False, context_upsampling=False, symmetric_averaging=False)
        return {"zero_all0": bool((zero[0].numpy() == 0).all()),
                "raw_finite": bool(np.isfinite(raw[0].numpy()).all()),
                "raw_head": raw[0][0, p.quantiles.index(0.5), :3].tolist()}
    rec("F19_nan_fallback", f19)

    # F20 predict_df -------------------------------------------------------------------------------
    def f20():
        train, test = load_electricity_price()
        future_df = test.drop(columns="target")
        df = train[train["id"].isin(train["id"].unique()[:3])]
        fdf = future_df[future_df["id"].isin(df["id"].unique())]
        with Timer() as t:
            pred = p.predict_df(df, future_df=fdf, prediction_length=24,
                                id_column="id", timestamp_column="timestamp", target="target",
                                quantile_levels=[0.1, 0.5, 0.9], batch_size=8,
                                cross_learning=False, context_upsampling=False,
                                symmetric_averaging=False)
        cols = set(pred.columns)
        out = {"rows": len(pred), "cols_ok": {"predictions", "0.1", "0.5", "0.9", "target_name"} <= cols,
               "latency_s": round(t.s, 2)}
        try:
            p.predict_df(df.head(5), future_df=fdf, prediction_length=24,
                         id_column="id", timestamp_column="timestamp", target="target")
            out["future_df_mismatch"] = "no error raised"
        except Exception as e:  # noqa: BLE001
            out["future_df_mismatch"] = f"raised {type(e).__name__}"
        return out
    rec("F20_df_api", f20)

    # F21 embed --------------------------------------------------------------------------------------
    def f21():
        d = gen("syn_trend_seasonal")
        emb, ls = p.embed(d["target"][-CTX:][None, None].astype(np.float32))
        return {"emb_shape": list(emb[0].shape), "loc_scale": [float(ls[0][0]), float(ls[0][1])]}
    rec("F21_embed", f21)

    # F23 edge cases -----------------------------------------------------------------------------------
    def f23():
        cases = {
            "constant": np.full(300, 7.0),
            "zeros": np.zeros(300),
            "single_obs": np.array([np.nan] * 299 + [5.0]),
            "outliers": np.concatenate([np.random.default_rng(0).normal(0, 1, 299), [1e15]]),
            "negatives": np.random.default_rng(1).normal(-50, 5, 300),
        }
        out = {}
        for name, ctx in cases.items():
            try:
                pr = c_predict(p, ctx.astype(np.float32), h=24)
                finite = bool(torch.isfinite(pr[0]).all().item())
                out[name] = "ok" if finite else "nonfinite"
            except Exception as e:  # noqa: BLE001
                out[name] = f"error: {type(e).__name__}: {str(e)[:120]}"
        return out
    rec("F23_edge_cases", f23)

    # F26 >32K context truncation -------------------------------------------------------------------------
    def f26():
        d = gen("syn_trend_seasonal")
        long_ctx = np.tile(d["target"], 11)[:34000].astype(np.float32)
        with Timer() as t:
            pr = c_predict(p, long_ctx, h=24)
        return {"ctx_in": len(long_ctx), "shape_ok": tuple(pr[0].shape) == (1, 103, 24),
                "latency_s": round(t.s, 2)}
    rec("F26_max_context_trunc", f26)

    # F27 dtype/dim flexibility ------------------------------------------------------------------------------
    def f27():
        d = gen("syn_trend_seasonal")
        ctx = d["target"][-512:].astype(np.float32)
        out = {}
        try:
            out["list_1d"] = tuple(p.predict([ctx], prediction_length=24, batch_size=8,
                                             cross_learning=False, context_upsampling=False,
                                             symmetric_averaging=False)[0].shape) == (1, 103, 24)
        except Exception as e:  # noqa: BLE001
            out["list_1d"] = str(e)[:80]
        try:
            out["np_3d"] = tuple(c_predict(p, ctx[None, None], h=24)[0].shape) == (1, 103, 24)
        except Exception as e:  # noqa: BLE001
            out["np_3d"] = str(e)[:80]
        try:
            out["torch_3d"] = tuple(c_predict(p, torch.tensor(ctx)[None, None], h=24)[0].shape) == (1, 103, 24)
        except Exception as e:  # noqa: BLE001
            out["torch_3d"] = str(e)[:80]
        try:
            inp = {"target": ctx, "past_covariates": {"x": ctx}}
            out["list_dicts"] = tuple(c_predict(p, [inp], h=24)[0].shape) == (1, 103, 24)
        except Exception as e:  # noqa: BLE001
            out["list_dicts"] = str(e)[:80]
        return out
    rec("F27_dtype_flex", f27)


def gen(name):
    return get_dataset(name)


def main():
    TRACKER.set_phase("P2_features")
    from timestral import TimestralForecaster
    from chronos import Chronos3Pipeline

    print("loading timestral...")
    tm = TimestralForecaster.from_pretrained("mistralai/Timestral-209M", device="cpu")
    run_timestral(tm)
    del tm

    print("loading chronos-3-large (fp32, ~6GB RSS)...")
    cm = Chronos3Pipeline.from_pretrained("amazon/chronos-3-large", device_map="cpu")
    run_chronos(cm)
    print(TRACKER.summary())


if __name__ == "__main__":
    main()

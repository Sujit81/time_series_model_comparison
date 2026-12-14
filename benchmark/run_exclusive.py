"""Exclusive-feature accuracy tests: does each feature actually improve forecasts?

E01 covariate benefit (synthetic, both)   E02 real known-future covariates (both)
E03 cross_learning benefit (chronos)      E04 aggregation vs summed quantiles (chronos)
E05 joint multivariate benefit (timestral) E06 categorical driver benefit (timestral)
E07 embed similarity sanity (chronos)
"""

import sys, json
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from lib import Timer, get_dataset, load_electricity_price, mase, wql, save_metrics
from tracker import ProgressTracker

TRACKER = ProgressTracker(Path(__file__).parent / "progress.json")
OUT = Path("benchmark/results")


def driven_series(t=3000, h=96, seed=7):
    """Target driven by known covariate: y = 20*sin(2pi t/24) + 15*promo + noise."""
    rng = np.random.default_rng(seed)
    x = np.arange(t + h)
    promo = (rng.random(t + h) < 0.08).astype(float) * rng.uniform(0.7, 1.3, t + h)
    y = 50 + 20 * np.sin(2 * np.pi * x / 24) + 15 * promo + rng.normal(0, 2, t + h)
    return y[:t], promo[:t], promo[t:], y[t:]  # ctx, past promo, future promo, truth


def main():
    from timestral import TimestralForecaster
    from chronos import Chronos3Pipeline
    tm = TimestralForecaster.from_pretrained("mistralai/Timestral-209M", device="cpu")
    cm = Chronos3Pipeline.from_pretrained("amazon/chronos-3-large", device_map="cpu")
    res = {}

    # ---------- E01 synthetic covariate-driven series -------------------------
    ctx, pcov, fcov, truth = driven_series()
    seas = 24
    fc = tm.forecast(ctx, prediction_length=96, symmetric_averaging=False)
    fc_cov = tm.forecast(ctx, prediction_length=96, symmetric_averaging=False,
                         known_covariates=pcov[None, :][:, -len(ctx):] if False else
                         np.concatenate([pcov[-len(ctx):], fcov])[None])
    c_pred = cm.predict(ctx[None, None].astype(np.float32), prediction_length=96, batch_size=8,
                        cross_learning=False, context_upsampling=False, symmetric_averaging=False)
    item = {"target": ctx.astype(np.float32),
            "past_covariates": {"promo": pcov[-len(ctx):].astype(np.float32)},
            "future_covariates": {"promo": fcov.astype(np.float32)}}
    c_pred_cov = cm.predict([item], prediction_length=96, batch_size=8,
                            cross_learning=False, context_upsampling=False, symmetric_averaging=False)
    res["E01_covariate_synthetic"] = {
        "timestral_no_cov": mase(truth, fc.median.ravel(), ctx, seas),
        "timestral_with_cov": mase(truth, fc_cov.median.ravel(), ctx, seas),
        "chronos_no_cov": mase(truth, c_pred[0][0, cm.quantiles.index(0.5)].numpy(), ctx, seas),
        "chronos_with_cov": mase(truth, c_pred_cov[0][0, cm.quantiles.index(0.5)].numpy(), ctx, seas)}

    # ---------- E02 real known-future covariates (electricity) ----------------
    train, test = load_electricity_price()
    df = train.merge(test, on=["id", "timestamp"], how="outer").sort_values("timestamp") \
        if False else None  # use test rows as future covariates source
    full = test  # test df: id, timestamp, target, Ampirion Load Forecast, PV+Wind Forecast
    past = train.tail(1024); fut = test.head(24)
    ctx = past["target"].to_numpy(); truth = fut["target"].to_numpy()
    load_p = past["Ampirion Load Forecast"].to_numpy(); load_f = fut["Ampirion Load Forecast"].to_numpy()
    pv_p = past["PV+Wind Forecast"].to_numpy(); pv_f = fut["PV+Wind Forecast"].to_numpy()
    fc = tm.forecast(ctx, prediction_length=24, symmetric_averaging=False)
    fc_cov = tm.forecast(ctx, prediction_length=24, symmetric_averaging=False,
                         known_covariates=np.stack([np.concatenate([load_p, load_f]),
                                                    np.concatenate([pv_p, pv_f])])[None])
    c = cm.predict(ctx[None, None].astype(np.float32), prediction_length=24, batch_size=8,
                   cross_learning=False, context_upsampling=False, symmetric_averaging=False)
    item = {"target": ctx.astype(np.float32),
            "past_covariates": {"load_f": load_p.astype(np.float32), "pv": pv_p.astype(np.float32)},
            "future_covariates": {"load_f": load_f.astype(np.float32), "pv": pv_f.astype(np.float32)}}
    c_cov = cm.predict([item], prediction_length=24, batch_size=8,
                       cross_learning=False, context_upsampling=False, symmetric_averaging=False)
    res["E02_covariate_real"] = {
        "timestral_no_cov": mase(truth, fc.median.ravel(), ctx, 24),
        "timestral_with_cov": mase(truth, fc_cov.median.ravel(), ctx, 24),
        "chronos_no_cov": mase(truth, c[0][0, cm.quantiles.index(0.5)].numpy(), ctx, 24),
        "chronos_with_cov": mase(truth, c_cov[0][0, cm.quantiles.index(0.5)].numpy(), ctx, 24)}

    # ---------- E03 cross_learning benefit ------------------------------------
    rng = np.random.default_rng(11)
    x = np.arange(600)
    base = np.sin(2 * np.pi * x / 24) + 0.4 * np.sin(2 * np.pi * x / 168)
    batch, truths = [], []
    for i in range(8):  # 8 related series, short history -> sharing should help
        s = 10 * base + rng.normal(0, 1.0, 600) + rng.uniform(-3, 3)
        batch.append(s[:504]); truths.append(s[504:600])
    X = np.stack(batch)[:, None].astype(np.float32)
    off = cm.predict(X, prediction_length=96, batch_size=8, cross_learning=False,
                     context_upsampling=False, symmetric_averaging=False)
    on = cm.predict(X, prediction_length=96, batch_size=8, cross_learning=True,
                    context_upsampling=False, symmetric_averaging=False)
    med_i = cm.quantiles.index(0.5)
    res["E03_cross_learning"] = {
        "mase_off": float(np.mean([mase(truths[i], off[i][0, med_i].numpy(), batch[i], 24) for i in range(8)])),
        "mase_on": float(np.mean([mase(truths[i], on[i][0, med_i].numpy(), batch[i], 24) for i in range(8)]))}

    # ---------- E04 aggregation vs summed quantiles ---------------------------
    ctx = train.tail(720)["target"].to_numpy(); truth = test.head(24)["target"].to_numpy()
    step = cm.predict(ctx[None, None].astype(np.float32), prediction_length=24, batch_size=8,
                      cross_learning=False, context_upsampling=False, symmetric_averaging=False)
    agg = cm.predict(ctx[None, None].astype(np.float32), prediction_length=24, batch_size=8,
                     aggregation="sum", cross_learning=False, context_upsampling=False,
                     symmetric_averaging=False)
    res["E04_aggregation"] = {
        "true_daily_sum": float(np.nansum(truth)),
        "sum_of_step_medians": float(np.sum(step[0][0, med_i].numpy())),
        "agg_median_direct": float(agg[0][0, med_i, 0]),
        "agg_q10": float(agg[0][0, cm.quantiles.index(0.1), 0]),
        "agg_q90": float(agg[0][0, cm.quantiles.index(0.9), 0])}

    # ---------- E05 timestral joint multivariate benefit ----------------------
    d = get_dataset("syn_multivariate")
    tgt = d["target"]  # (3,T) correlated variates
    ctxv, truth = tgt[:, -1024 - 96:-96], tgt[0, -96:]
    uni = tm.forecast(ctxv[0], prediction_length=96, symmetric_averaging=False)
    joint = tm.forecast(ctxv[None], prediction_length=96, symmetric_averaging=False)
    res["E05_joint_multivariate"] = {
        "mase_univariate": mase(truth, uni.median.ravel(), np.nan_to_num(ctxv[0]), 24),
        "mase_joint": mase(truth, joint.median[0, 0].numpy(), np.nan_to_num(ctxv[0]), 24)}

    # ---------- E06 timestral categorical driver ------------------------------
    rng = np.random.default_rng(5)
    x = np.arange(3000 + 96)
    daytype = (x // 24) % 5  # 5 day types -> different levels
    level = np.array([0, 5, 10, -8, 15])[daytype]
    y = 50 + 20 * np.sin(2 * np.pi * x / 24) + level + rng.normal(0, 1.5, len(x))
    ctx, truth = y[:3000], y[3000:]
    cat = daytype[None]
    fc = tm.forecast(ctx, prediction_length=96, symmetric_averaging=False)
    fc_c = tm.forecast(ctx, prediction_length=96, symmetric_averaging=False,
                       categorical_known_covariates=cat)
    res["E06_categorical_driver"] = {
        "mase_no_cat": mase(truth, fc.median.ravel(), ctx, 24),
        "mase_with_cat": mase(truth, fc_c.median.ravel(), ctx, 24)}

    # ---------- E07 chronos embed similarity -----------------------------------
    emb = []
    for s in [batch[0], batch[1], rng.normal(0, 1, 504).cumsum()]:
        e, _ = cm.embed(s[None, None].astype(np.float32))
        emb.append(e[0].numpy().ravel())
    emb = [v / np.linalg.norm(v) for v in emb]
    res["E07_embed"] = {
        "cos_similar_pair": float(emb[0] @ emb[1]),
        "cos_dissimilar": float(emb[0] @ emb[2])}

    save_metrics("exclusive_features", "both", res)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()

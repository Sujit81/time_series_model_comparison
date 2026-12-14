"""P4: rolling-origin backtest (5 domains), electricity covariate backtest via
predict_df, cross_learning short-context test, robust stats. R01/R02/R04/R05."""

import sys, json
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from lib import Timer, mase, save_metrics
from tracker import ProgressTracker
from run_domains import chronos_ds, stocks, CK

TRACKER = ProgressTracker(Path(__file__).parent / "progress.json")
ORIGINS = 3


def wilcoxon_p(diffs):
    """Signed-rank-ish p via normal approx on sign test (scipy-free)."""
    d = np.asarray(diffs)[np.asarray(diffs) != 0]
    n = len(d)
    if n < 8:
        return None
    w = (d > 0).sum()
    z = abs(w - n / 2) / np.sqrt(n / 4)
    from math import erfc
    return float(erfc(z / np.sqrt(2)))


def run(m, fns):
    for tid, fn in fns.items():
        with TRACKER.test(tid, m) as r:
            r["metrics_file"] = save_metrics(tid, m, fn())
        print(f"  {m} {tid}: ok")


def main():
    from timestral import TimestralForecaster
    from chronos import Chronos3Pipeline
    tm = TimestralForecaster.from_pretrained("mistralai/Timestral-209M", device="cpu")
    cm = Chronos3Pipeline.from_pretrained("amazon/chronos-3-large", device_map="cpu")
    tmi = tm.quantile_levels.index(0.5)
    cmi = cm.quantiles.index(0.5)

    def t_med(ctx, h):
        return tm.forecast(ctx, prediction_length=h).median.ravel()

    def c_med(ctx, h, **kw):
        x = np.asarray(ctx, dtype=np.float32)[None, None]
        pr = cm.predict(x, prediction_length=h, batch_size=8, **{**CK, **kw})
        return pr[0][0, cmi].numpy()

    DOM = {"stocks": lambda: stocks(8), "energy": lambda: chronos_ds("monash_electricity_hourly", n=8),
           "weather": lambda: chronos_ds("monash_weather", n=8),
           "transport": lambda: chronos_ds("uber_tlc_hourly", n=8),
           "retail": lambda: chronos_ds("dominick", n=8, ctx=200, h=12, season=52)}

    # ---------- R01 + R05: rolling backtest + robust stats --------------------
    def r01(model_fn):
        out = {}
        for dom, loader in DOM.items():
            d = loader(); seas = d["season"]
            h = 12 if dom == "retail" else 24
            ctx = 200 if dom == "retail" else 512
            per = []
            for sid, y, *_ in d["items"]:
                for k in range(ORIGINS):
                    end = len(y) - k * h
                    ctx_a, truth = y[max(0, end - ctx - h):end - h], y[end - h:end]
                    if len(ctx_a) < ctx // 2 or len(truth) < h:
                        continue
                    ok = ~np.isnan(truth)
                    per.append(mase(truth[ok], model_fn(np.nan_to_num(ctx_a), h)[ok],
                                    np.nan_to_num(ctx_a), seas))
            per = np.asarray(per)
            out[dom] = {"n_eval": int(per.size), "mean": float(np.nanmean(per)),
                        "median": float(np.nanmedian(per)),
                        "p90": float(np.nanpercentile(per, 90))}
        return out

    def r01t(): return r01(t_med)
    def r01c(): return r01(c_med)

    # ---------- R02: electricity covariates via predict_df ---------------------
    def r02(model):
        from lib import load_electricity_price
        import pandas as pd
        train, test = load_electricity_price()
        covs = ["Ampirion Load Forecast", "PV+Wind Forecast"]
        full = pd.concat([train, test]).sort_values("timestamp").reset_index(drop=True)
        res = {"no_cov": [], "with_cov": []}
        for k in range(ORIGINS):
            h = 24
            end = len(full) - k * h
            hist = full.iloc[max(0, end - 512 - h):end - h]
            fut = full.iloc[end - h:end]
            truth = fut["target"].to_numpy(float)
            if model == "timestral_209m":
                ctx = hist["target"].to_numpy(float)
                base = t_med(ctx, h)
                kc = np.stack([np.concatenate([hist[c].to_numpy(float), fut[c].to_numpy(float)])
                               for c in covs])[None]
                cov = tm.forecast(ctx, prediction_length=h, known_covariates=kc).median.ravel()
            else:
                past = hist.rename(columns={"id": "item_id"})[["item_id", "timestamp", "target", *covs]]
                fdf = fut[["id", "timestamp", *covs]].rename(columns={"id": "item_id"})
                b = cm.predict_df(past[["item_id", "timestamp", "target"]], prediction_length=h,
                                  id_column="item_id", timestamp_column="timestamp",
                                  target="target", quantile_levels=[0.5], batch_size=8, **CK)
                base = b["0.5"].to_numpy(float)
                c = cm.predict_df(past, future_df=fdf, prediction_length=h,
                                  id_column="item_id", timestamp_column="timestamp",
                                  target="target", quantile_levels=[0.5], batch_size=8, **CK)
                cov = c["0.5"].to_numpy(float)
            tr = hist["target"].to_numpy(float)
            res["no_cov"].append(mase(truth, base, np.nan_to_num(tr), 24))
            res["with_cov"].append(mase(truth, cov, np.nan_to_num(tr), 24))
        return {k: {"mean": float(np.mean(v)), "windows": v} for k, v in res.items()}

    # ---------- R04: cross_learning short ctx ---------------------------------
    def r04():
        rng = np.random.default_rng(11)
        out = {}
        for ctx in (48, 96):
            x = np.arange(ctx + 96)
            base = np.sin(2 * np.pi * x / 24) + 0.4 * np.sin(2 * np.pi * x / 168)
            batch, truths = [], []
            for i in range(16):
                s = 10 * base + rng.normal(0, 1.5, len(x)) + rng.uniform(-3, 3)
                batch.append(s[:ctx]); truths.append(s[ctx:])
            X = np.stack(batch)[:, None].astype(np.float32)
            r = {}
            for cl in (False, True):
                pr = cm.predict(X, prediction_length=96, batch_size=16,
                                **{**CK, "cross_learning": cl})
                r[f"cl_{cl}"] = float(np.mean([
                    mase(truths[i], pr[i][0, cmi].numpy(), batch[i], 24) for i in range(16)]))
            out[f"ctx_{ctx}"] = r
        return out

    print("--- timestral")
    run("timestral_209m", {"R01_rolling_backtest": r01t,
                           "R02_cov_backtest": lambda: r02("timestral_209m")})
    print("--- chronos")
    run("chronos3_large", {"R01_rolling_backtest": r01c,
                           "R02_cov_backtest": lambda: r02("chronos3_large"),
                           "R04_cross_short": r04})

    # ---------- R05 stats over R01 ---------------------------------------------
    def stats(model):
        f = Path(f"benchmark/results/R01_rolling_backtest/{model}/metrics.json")
        d = json.load(open(f))
        # recompute win-rate needs per-eval values -> re-run cheap part is skipped;
        # store aggregate summary here (per-eval arrays are in R01 metrics already aggregated)
        return d
    # win-rate + wilcoxon need paired per-eval arrays: compute inline quickly
    def paired():
        rng_d = {}
        for dom, loader in DOM.items():
            d = loader(); seas = d["season"]
            h = 12 if dom == "retail" else 24
            ctx = 200 if dom == "retail" else 512
            tt, cc = [], []
            for sid, y, *_ in d["items"]:
                for k in range(ORIGINS):
                    end = len(y) - k * h
                    ctx_a, truth = y[max(0, end - ctx - h):end - h], y[end - h:end]
                    if len(ctx_a) < ctx // 2 or len(truth) < h:
                        continue
                    ok = ~np.isnan(truth); tr = np.nan_to_num(ctx_a)
                    tt.append(mase(truth[ok], t_med(tr, h)[ok], tr, seas))
                    cc.append(mase(truth[ok], c_med(tr, h)[ok], tr, seas))
            tt, cc = np.asarray(tt), np.asarray(cc)
            rng_d[dom] = {"n": int(tt.size),
                          "win_rate_timestral": float((tt < cc).mean()),
                          "median_diff_T_minus_C": float(np.median(tt - cc)),
                          "wilcoxon_p": wilcoxon_p(tt - cc)}
        return rng_d
    paired_res = paired()
    for m in ("timestral_209m", "chronos3_large"):
        with TRACKER.test("R05_stats", m) as r:
            r["metrics_file"] = save_metrics("R05_stats", m, paired_res)
    print(json.dumps(paired_res, indent=1))
    print(TRACKER.summary())


if __name__ == "__main__":
    main()

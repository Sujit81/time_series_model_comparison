"""5-domain real-data benchmark (HF datasets) — both models, recommended configs.

Domains: stocks, energy, weather, transport, retail/demand.
Modes: default (recommended flags on) + covariate-enhanced where covariates exist.
"""

import sys, json, time
from pathlib import Path
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
from lib import Timer, mase, wql, picp, save_metrics

N_SERIES, CTX, H = 16, 512, 24
CK = dict(cross_learning=True, context_upsampling=True, symmetric_averaging=True,
          clip_nonnegative=False, snap_integers=False)  # chronos "recommended"


def stocks(n=16, ctx=CTX, h=H):
    from datasets import load_dataset
    ds = load_dataset("younginpiniti/us-stocks-daily-all", streaming=True, split="train")
    out, vols, seen = {}, {}, []
    for r in ds:
        t = r["Ticker"]
        if t not in seen:
            seen.append(t); out[t], vols[t] = [], []
        out[t].append(float(r["Close"])); vols[t].append(float(r["Volume"] or 0))
        if len(seen) >= n and len(out[seen[-1]]) >= ctx + h + 60:
            break
    items = [(t, np.array(out[t]), np.array(vols[t])) for t in seen
             if len(out[t]) >= ctx + h]
    return {"season": 5, "freq": "B", "items": items[:n]}


def chronos_ds(cfg, n=16, ctx=CTX, h=H, season=24, subset=None):
    from datasets import load_dataset
    ds = load_dataset("autogluon/chronos_datasets", cfg, split="train", streaming=True)
    items = []
    for r in ds:
        if subset and r.get("subset") != subset:
            continue
        y = np.asarray(r["target"], dtype=np.float64)
        if len(y) >= ctx + h:
            items.append((r["id"], y, None))
        if len(items) >= n:
            break
    return {"season": season, "freq": "h", "items": items}


def agg_metrics(rows):
    keys = ["mase", "wql", "picp80", "lat_s"]
    return {k: round(float(np.nanmean([r[k] for r in rows])), 4) for k in keys}


def main():
    from timestral import TimestralForecaster
    from chronos import Chronos3Pipeline
    tm = TimestralForecaster.from_pretrained("mistralai/Timestral-209M", device="cpu")
    cm = Chronos3Pipeline.from_pretrained("amazon/chronos-3-large", device_map="cpu")
    tq, cq = tm.quantile_levels, cm.quantiles
    tmi, cmi = tq.index(0.5), cq.index(0.5)
    tlo, thi = tq.index(0.1), tq.index(0.9)
    clo, chi = cq.index(0.1), cq.index(0.9)
    res = {}

    DOMAINS = {
        "stocks": lambda: stocks(),
        "energy": lambda: chronos_ds("monash_electricity_hourly", season=24),
        "weather": lambda: chronos_ds("monash_weather", season=7),
        "transport": lambda: chronos_ds("uber_tlc_hourly", season=24),
        "retail": lambda: chronos_ds("monash_car_parts", ctx=120, h=12, season=12),
    }

    for domain, loader in DOMAINS.items():
        print(f"--- {domain}")
        try:
            d = loader()
        except Exception as e:
            res[domain] = {"error": f"{type(e).__name__}: {str(e)[:120]}"}; continue
        items, seas = d["items"], d["season"]
        ctx = CTX if domain != "retail" else 120
        h = H if domain != "retail" else 12
        trows, crows, trows_c, crows_c = [], [], [], []
        for sid, y, cov in items:
            ctx_a, truth = y[-ctx - h:-h], y[-h:]
            train = np.nan_to_num(ctx_a)
            ok = ~np.isnan(truth)
            # --- timestral default ---
            with Timer() as t:
                fc = tm.forecast(ctx_a, prediction_length=h)
            q = fc.quantiles.numpy()[0, 0].T[:, ok]  # (21,H)->(21,H')
            trows.append({"mase": mase(truth[ok], q[tmi], train, seas),
                          "wql": wql(truth[ok], q, tq),
                          "picp80": picp(truth[ok], q[tlo], q[thi]), "lat_s": t.s})
            # --- chronos recommended ---
            with Timer() as t:
                pr = cm.predict(ctx_a.astype(np.float32)[None, None],
                                prediction_length=h, batch_size=8, **CK)
            q = pr[0][0].numpy()[:, ok]
            crows.append({"mase": mase(truth[ok], q[cmi], train, seas),
                          "wql": wql(truth[ok], q, cq),
                          "picp80": picp(truth[ok], q[clo], q[chi]), "lat_s": t.s})
            # --- covariate variants (stocks: Volume; transport: hour-of-day) ---
            if domain == "stocks" and cov is not None:
                v_past = cov[-ctx - h:-h]
                with Timer() as t:
                    fc2 = tm.forecast(ctx_a, prediction_length=h,
                                      past_covariates=v_past[None])
                q2 = fc2.quantiles.numpy()[0, 0].T[:, ok]
                trows_c.append({"mase": mase(truth[ok], q2[tmi], train, seas), "lat_s": t.s})
                item = {"target": ctx_a.astype(np.float32),
                        "past_covariates": {"volume": v_past.astype(np.float32)}}
                with Timer() as t:
                    pr2 = cm.predict([item], prediction_length=h, batch_size=8, **CK)
                q2 = pr2[0][0].numpy()[:, ok]
                crows_c.append({"mase": mase(truth[ok], q2[cmi], train, seas), "lat_s": t.s})
            if domain == "transport":
                n = len(ctx_a) + h
                hod = np.sin(2 * np.pi * np.arange(n) / 24)  # hour-of-day known
                with Timer() as t:
                    fc2 = tm.forecast(ctx_a, prediction_length=h,
                                      known_covariates=hod[None])
                q2 = fc2.quantiles.numpy()[0, 0].T[:, ok]
                trows_c.append({"mase": mase(truth[ok], q2[tmi], train, seas), "lat_s": t.s})
                item = {"target": ctx_a.astype(np.float32),
                        "past_covariates": {"hod": hod[:-h].astype(np.float32)},
                        "future_covariates": {"hod": hod[-h:].astype(np.float32)}}
                with Timer() as t:
                    pr2 = cm.predict([item], prediction_length=h, batch_size=8, **CK)
                q2 = pr2[0][0].numpy()[:, ok]
                crows_c.append({"mase": mase(truth[ok], q2[cmi], train, seas), "lat_s": t.s})

        res[domain] = {"n_series": len(items), "ctx": ctx, "h": h,
                       "timestral": agg_metrics(trows), "chronos": agg_metrics(crows)}
        if trows_c:
            res[domain]["timestral_cov"] = {"mase": round(float(np.mean([r["mase"] for r in trows_c])), 4),
                                            "lat_s": round(float(np.mean([r["lat_s"] for r in trows_c])), 2)}
            res[domain]["chronos_cov"] = {"mase": round(float(np.mean([r["mase"] for r in crows_c])), 4),
                                          "lat_s": round(float(np.mean([r["lat_s"] for r in crows_c])), 2)}
        print(f"    T={res[domain]['timestral']['mase']:.3f}  C={res[domain]['chronos']['mase']:.3f}")

    save_metrics("domain_benchmark", "both", res)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()

"""Head-to-head quality: same data, same ctx/horizon, two flag modes per model.

Modes: "fast" = all optional flags off; "default" = library defaults.
Metrics per cell: MASE, sMAPE, WQL (level-normalized), PICP@80, MPIW@80, latency.
"""

import sys, time, json
from pathlib import Path
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
from lib import Timer, get_dataset, load_airpassengers, load_electricity_price
from lib import mase, smape, wql, picp, mpiw, save_metrics

def cells():
    out = []
    for ds in ("syn_trend_seasonal", "syn_level_shift", "syn_intermittent", "syn_missing"):
        y = get_dataset(ds)["target"]
        for ctx in (512, 4096):
            out.append((ds, y, ctx, 96, 24))
    y = load_airpassengers()["#Passengers"].to_numpy(float)
    out.append(("airpassengers", y, 108, 24, 12))
    train, _ = load_electricity_price()
    for sid in train["id"].unique()[:3]:
        s = train[train["id"] == sid]["target"].to_numpy(float)
        out.append((f"electricity:{sid}", s, 512, 24, 24))
    return out

def tm_q(fc):  # (1,1,H,21) -> (21,H)
    return fc.quantiles.numpy()[0, 0].T

def ch_q(pr, levels):  # (1,103,H) -> (103,H)
    return pr[0][0].numpy()

def evaluate(name, y, ctx, h, seas, q, levels):
    ctx_a, truth = y[-ctx - h:-h], y[-h:]
    ok = ~np.isnan(truth)
    q = q[:, ok]
    truth = truth[ok]
    qm = q[levels.index(0.5)]; ql = q[levels.index(0.1)]; qh = q[levels.index(0.9)]
    train = np.nan_to_num(ctx_a)
    return {"mase": mase(truth, qm, train, seas), "smape": smape(truth, qm),
            "wql": wql(truth, q, levels), "picp80": picp(truth, ql, qh),
            "mpiw80": mpiw(ql, qh), "n_eval": int(ok.sum())}

def main():
    from timestral import TimestralForecaster
    from chronos import Chronos3Pipeline
    tm = TimestralForecaster.from_pretrained("mistralai/Timestral-209M", device="cpu")
    cm = Chronos3Pipeline.from_pretrained("amazon/chronos-3-large", device_map="cpu")
    clv = cm.quantiles

    results = {}
    for name, y, ctx, h, seas in cells():
        results[name] = {}
        # timestral fast / default
        for mode, kw in (("fast", {"symmetric_averaging": False}), ("default", {})):
            ctx_a = y[-ctx - h:-h]
            with Timer() as t:
                fc = tm.forecast(ctx_a, prediction_length=h, **kw)
            r = evaluate(name, y, ctx, h, seas, tm_q(fc), tm.quantile_levels)
            r["lat_s"] = round(t.s, 2); results[name][f"timestral_{mode}"] = r
        # chronos fast / default
        for mode, kw in (("fast", {"cross_learning": False, "context_upsampling": False,
                                   "symmetric_averaging": False, "clip_nonnegative": False,
                                   "snap_integers": False}),
                         ("default", {})):
            ctx_a = np.asarray(y[-ctx - h:-h], dtype=np.float32)[None, None]
            with Timer() as t:
                pr = cm.predict(ctx_a, prediction_length=h, batch_size=8, **kw)
            r = evaluate(name, y, ctx, h, seas, ch_q(pr, clv), clv)
            r["lat_s"] = round(t.s, 2); results[name][f"chronos_{mode}"] = r
        print(f"{name} done")

    save_metrics("quality_head2head", "both", results)
    print(json.dumps(results, indent=1)[:3000])

if __name__ == "__main__":
    main()

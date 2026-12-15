"""SML19 — stratified paired bootstrap on per-item MASE.

Reads benchmark/results/significance/<model>.npz and for every pair of
models resamples item indices *within each domain* (stratified — domains
differ in difficulty), pools, and asks how often the mean-MASE sign of
(A - B) flips. Two-sided bootstrap p-value + P(A beats B).

Run anywhere with numpy:
  python benchmark/analyze_signif.py

Writes benchmark/results/significance/pairwise.json
"""
from __future__ import annotations

import json
from itertools import combinations
from pathlib import Path

import numpy as np

import os
ROOT = Path(__file__).parent / "results" / os.environ.get("SIGNIF_DIR", "significance")
DOMS = ["stocks", "energy", "weather", "transport", "retail"]
B = 20_000


def load(name):
    z = np.load(ROOT / f"{name}.npz")
    return {dom: z[f"{dom}::mase"] for dom in DOMS if f"{dom}::mase" in z}


def paired_pvals(va, vb, rng):
    """Bootstrap P(A<B) via stratified resampling of shared valid items."""
    diffs = []
    for dom in DOMS:
        a, b = va.get(dom), vb.get(dom)
        if a is None:
            continue
        ok = np.isfinite(a) & np.isfinite(b)
        if ok.sum():
            diffs.append((a[ok] - b[ok], dom))
    if not diffs:
        return None
    # overall mean diff pooled across domains + stratified resample
    flat = np.concatenate([d for d, _ in diffs])
    obs = float(flat.mean())
    wins = 0
    n = len(flat)
    idx_by_dom = [(d, len(d)) for d, _ in diffs]
    for _ in range(B):
        parts = [d[rng.integers(0, k, k)] for d, k in idx_by_dom]
        mu = np.concatenate(parts).mean()
        wins += mu < 0  # resampled A-B < 0 => A wins this replicate
    p_win = wins / B
    pval = 2 * min(p_win, 1 - p_win)  # two-sided
    return {"delta": round(obs, 4), "P_a_lt_b": round(p_win, 4),
            "p_two_sided": round(min(pval, 1.0), 4), "n_items": n}


def main():
    models = sorted(p.stem for p in ROOT.glob("*.npz"))
    vecs = {m: load(m) for m in models}
    rng = np.random.default_rng(7)
    out = {"B": B, "method": "stratified paired bootstrap, pooled mean MASE diff, "
                              "aligned items only", "models": models, "pairs": {}}
    for a, b in combinations(models, 2):
        r = paired_pvals(vecs[a], vecs[b], rng)
        if r:
            out["pairs"][f"{a} vs {b}"] = r
            sig = "*" if r["p_two_sided"] < 0.05 else " "
            print(f"{a:22s} vs {b:22s} delta={r['delta']:+.3f} "
                  f"P({a[:12]}<)={r['P_a_lt_b']:.3f} p={r['p_two_sided']:.4f}{sig}")
    json.dump(out, open(ROOT / "pairwise.json", "w"), indent=1)
    print(f"\n-> {ROOT/'pairwise.json'}")


if __name__ == "__main__":
    main()

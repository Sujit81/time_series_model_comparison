"""Dump the 5 benchmark domains to an npz cache so satellite venvs can run
the same protocol without the `datasets` package. Run once in the main venv:
    python benchmark/dump_domain_cache.py
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import importlib.util

spec = importlib.util.spec_from_file_location("run_domains", Path(__file__).parent / "run_domains.py")
mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)

out = Path(__file__).parent / "results" / "domains_cache.npz"
DOMAINS = {
    "stocks": mod.stocks(),
    "energy": mod.chronos_ds("monash_electricity_hourly"),
    "weather": mod.chronos_ds("monash_weather", season=7),
    "transport": mod.chronos_ds("uber_tlc_hourly"),
    "retail": mod.chronos_ds("dominick", ctx=200, h=12, season=52),
}
arr = {}
for dom, d in DOMAINS.items():
    for i, (sid, y, cov) in enumerate(d["items"]):
        arr[f"{dom}::{i}::y"] = np.asarray(y, dtype=np.float64)
    arr[f"{dom}::season"] = np.array([d["season"]])
    arr[f"{dom}::n"] = np.array([len(d["items"])])
np.savez(out, **arr)
print(f"wrote {out}: {sum(1 for k in arr if '::y' in k)} series across {len(DOMAINS)} domains")

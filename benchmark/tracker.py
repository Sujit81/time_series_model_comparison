"""Progress tracker for the timestral_vs_chronos3 benchmark.

State lives in a JSON file (default: benchmark/progress.json). Every test id in
plan.json gets a per-model status entry. Use from test scripts or the CLI:

    python benchmark/tracker.py status            # progress summary
    python benchmark/tracker.py report            # per-test table
    python benchmark/tracker.py phase P2_features # set current phase
    python benchmark/tracker.py start F03_multivariate chronos3_large
    python benchmark/tracker.py done F03_multivariate chronos3_large results/F03/metrics.json
    python benchmark/tracker.py fail F04_past_cov timestral_209m "error text"
    python benchmark/tracker.py skip F24_compile chronos3_large "optional on CPU"
    python benchmark/tracker.py note F10_horizon_long both "took 12m on CPU"

Library usage inside test scripts:

    from tracker import ProgressTracker
    t = ProgressTracker("benchmark/progress.json")
    with t.test("F02_univariate", "timestral_209m") as run:
        ...                     # run.metrics_file = "..." to attach
    # auto-marks passed/failed on exit
"""

from __future__ import annotations

import json
import sys
import time
from contextlib import contextmanager
from pathlib import Path

DEFAULT_FILE = Path(__file__).parent / "progress.json"
STATUSES = ("pending", "running", "passed", "failed", "skipped")
MODEL_KEYS = ("timestral_209m", "chronos3_large")


def _now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S")


class ProgressTracker:
    def __init__(self, path: str | Path = DEFAULT_FILE):
        self.path = Path(path)
        if self.path.exists():
            self.data = json.loads(self.path.read_text())
        else:
            self.data = {
                "run": {"phase": "P0_setup", "status": "in_progress",
                        "created_at": _now(), "updated_at": _now()},
                "tests": {},
            }
            self._save()

    def _save(self) -> None:
        self.data["run"]["updated_at"] = _now()
        self.path.write_text(json.dumps(self.data, indent=1, sort_keys=True) + "\n")

    def _entry(self, test_id: str, model: str) -> dict:
        return self.data["tests"].setdefault(
            test_id, {m: {"status": "pending"} for m in MODEL_KEYS}
        ).setdefault(model, {"status": "pending"})

    # --- mutators -----------------------------------------------------------
    def set_phase(self, phase: str) -> None:
        self.data["run"]["phase"] = phase
        self._save()

    def start(self, test_id: str, model: str) -> None:
        e = self._entry(test_id, model)
        e.update(status="running", started_at=_now(), error=None)
        self._save()

    def done(self, test_id: str, model: str,
             metrics_file: str | None = None, notes: str | None = None) -> None:
        e = self._entry(test_id, model)
        started = e.get("started_at")
        e.update(status="passed", ended_at=_now())
        if started:
            e["duration_s"] = round(
                time.mktime(time.strptime(_now(), "%Y-%m-%dT%H:%M:%S"))
                - time.mktime(time.strptime(started, "%Y-%m-%dT%H:%M:%S")), 2)
        if metrics_file:
            e["metrics_file"] = metrics_file
        if notes:
            e["notes"] = notes
        self._save()

    def fail(self, test_id: str, model: str, error: str) -> None:
        e = self._entry(test_id, model)
        e.update(status="failed", ended_at=_now(), error=error[:500])
        self._save()

    def skip(self, test_id: str, model: str, reason: str) -> None:
        e = self._entry(test_id, model)
        e.update(status="skipped", ended_at=_now(), error=reason[:500])
        self._save()

    def note(self, test_id: str, model: str, text: str) -> None:
        e = self._entry(test_id, model)
        e["notes"] = text[:500]
        self._save()

    @contextmanager
    def test(self, test_id: str, model: str):
        """Context manager: start -> yield entry -> passed / failed on exception."""
        self.start(test_id, model)
        entry = self._entry(test_id, model)
        try:
            yield entry
        except Exception as exc:  # noqa: BLE001 - record then re-raise
            self.fail(test_id, model, f"{type(exc).__name__}: {exc}")
            raise
        else:
            self.done(test_id, model, metrics_file=entry.get("metrics_file"))

    # --- reads ---------------------------------------------------------------
    def summary(self) -> dict:
        counts = {s: 0 for s in STATUSES}
        for test in self.data["tests"].values():
            for e in test.values():
                counts[e.get("status", "pending")] += 1
        total = sum(counts.values()) or 1
        done = counts["passed"] + counts["failed"] + counts["skipped"]
        return {
            "phase": self.data["run"]["phase"],
            "updated_at": self.data["run"]["updated_at"],
            "total_entries": total,
            **counts,
            "pct_complete": round(100 * done / total, 1),
        }


def _cli() -> int:
    path = DEFAULT_FILE
    argv = [a for a in sys.argv[1:] if not a.startswith("--file=")]
    for a in sys.argv[1:]:
        if a.startswith("--file="):
            path = Path(a.split("=", 1)[1])
    t = ProgressTracker(path)
    cmd = argv[0] if argv else "status"

    if cmd == "status":
        s = t.summary()
        print(f"phase={s['phase']}  updated={s['updated_at']}")
        print(f"complete={s['pct_complete']}%  passed={s['passed']}  "
              f"failed={s['failed']}  skipped={s['skipped']}  "
              f"running={s['running']}  pending={s['pending']}  total={s['total_entries']}")
        return 0
    if cmd == "report":
        for tid in sorted(t.data["tests"]):
            row = "  ".join(
                f"{m}:{e.get('status','?')[0]}" for m, e in sorted(t.data["tests"][tid].items()))
            print(f"{tid:24s} {row}")
        return 0
    if cmd == "phase" and len(argv) == 2:
        t.set_phase(argv[1]); return 0
    if cmd == "start" and len(argv) == 3:
        t.start(argv[1], argv[2]); return 0
    if cmd == "done" and len(argv) >= 3:
        t.done(argv[1], argv[2], metrics_file=argv[3] if len(argv) > 3 else None); return 0
    if cmd == "fail" and len(argv) == 4:
        t.fail(argv[1], argv[2], argv[3]); return 0
    if cmd == "skip" and len(argv) == 4:
        t.skip(argv[1], argv[2], argv[3]); return 0
    if cmd == "note" and len(argv) == 4:
        t.note(argv[1], argv[2], argv[3]); return 0
    if cmd == "init":
        print(f"initialized {path}"); return 0
    print(__doc__)
    return 1


if __name__ == "__main__":
    raise SystemExit(_cli())

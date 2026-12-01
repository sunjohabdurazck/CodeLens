"""Results ledger: every number that appears in the thesis must trace to a file, seed, config and commit.

Usage::

    from codelens.evaluation.ledger import Ledger
    L = Ledger("results/ledger.jsonl")
    L.record("M5.mae", value=0.0, ci=(0.0, 0.0), predictions="results/preds/M5_seed1.csv",
             config="configs/experiment.yaml", seed=1, split="test", note="...")
    Ledger.verify("results/ledger.jsonl")   # re-hashes every referenced file; non-zero exit on drift

The example above uses 0.0 placeholders on purpose: the ledger never contains numbers that did not come from
a run. ``scripts/make_tables.py`` should build every table in the thesis *from* the ledger, so a number cannot
be typed by hand (the original ``make_report_assets.py`` hard-coded the pass-through counts).
"""
from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def git_state() -> dict:
    def run(*a):
        try:
            return subprocess.run(["git", *a], capture_output=True, text=True, timeout=10).stdout.strip()
        except Exception:  # noqa: BLE001
            return ""
    return {"commit": run("rev-parse", "HEAD") or "unknown", "dirty": bool(run("status", "--porcelain"))}


class Ledger:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def record(self, name: str, value: float, predictions: str, config: str, seed: int, split: str,
               ci: Optional[tuple[float, float]] = None, note: str = "") -> dict:
        row = {
            "name": name, "value": value, "ci95": list(ci) if ci else None, "split": split, "seed": seed,
            "predictions_file": predictions, "predictions_sha256": sha256_file(predictions),
            "config_file": config, "config_sha256": sha256_file(config),
            "git": git_state(), "utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), "note": note,
        }
        if row["git"]["dirty"]:
            row["warning"] = "working tree dirty: result not reproducible from commit alone"
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")
        return row

    @staticmethod
    def verify(path: str | Path) -> int:
        bad = 0
        for line in Path(path).read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            for key in ("predictions", "config"):
                f, h = r[f"{key}_file"], r[f"{key}_sha256"]
                if not Path(f).exists() or sha256_file(f) != h:
                    print(f"DRIFT {r['name']}: {f}", file=sys.stderr)
                    bad += 1
        return bad


if __name__ == "__main__":  # python -m codelens.evaluation.ledger results/ledger.jsonl
    sys.exit(1 if Ledger.verify(sys.argv[1]) else 0)

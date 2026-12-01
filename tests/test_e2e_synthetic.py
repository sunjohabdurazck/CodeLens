"""End-to-end CPU smoke test on SYNTHETIC conversations (not research data): build -> baselines -> evaluate."""
import json
import random
import subprocess
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def _conv(i, rng):
    body = "\n".join(f"    x{j} = {rng.randint(1, 99)} * value" for j in range(rng.randint(1, 12)))
    code = f"def func_{i}(value):\n{body}\n    return x0 + {i}\n"
    prompt = f"Write a python function number {i} that " + " ".join(rng.choice(["computes", "returns", "must", "input", "sums", "example"]) for _ in range(rng.randint(3, 25)))
    secret = ("EA" + "AB" + "z7" * 30) if i % 25 == 0 else ""
    if secret: code += f"TOKEN = '{secret}'\n"
    return {"conversation_hash": f"h{i}", "model": "gpt-4", "toxic": False,
            "conversation": [{"role": "user", "content": prompt, "hashed_ip": f"ip{i % 30}", "toxic": False},
                             {"role": "assistant", "content": f"Sure:\n```python\n{code}```\n", "hashed_ip": None, "toxic": False}]}


def test_pipeline_runs_and_quarantines(tmp_path):
    rng = random.Random(0)
    raw = tmp_path / "raw.jsonl"
    raw.write_text("\n".join(json.dumps(_conv(i, rng)) for i in range(200)))
    env = {"PYTHONPATH": str(ROOT / "src"), "PATH": "/usr/bin:/bin:/usr/local/bin"}
    run = lambda *a: subprocess.run([sys.executable, *a], capture_output=True, text=True, cwd=ROOT, env={**env}, check=True)
    run("scripts/build_dataset.py", "--raw", str(raw), "--out", str(tmp_path / "proc"))
    funnel = json.loads((tmp_path / "proc/funnel.json").read_text())
    assert funnel["funnel"]["quarantined_secret"] == 8            # i % 25 == 0 -> 8 records
    assert "EAAB" not in (tmp_path / "proc/funnel.json").read_text()
    df = pd.read_csv(tmp_path / "proc/dataset.csv")
    assert not df.code.str.contains("EAAB").any()
    assert set(df.split) == {"train", "val", "test"}
    run("scripts/run_baselines.py", "--data", str(tmp_path / "proc/dataset.csv"), "--out", str(tmp_path / "preds"))
    run("scripts/evaluate.py", "--data", str(tmp_path / "proc/dataset.csv"), "--preds", str(tmp_path / "preds"),
        "--out", str(tmp_path / "tables"), "--ledger", str(tmp_path / "ledger.jsonl"),
        "--compare", "M1_gbm_features:M1_ridge_features")
    res = pd.read_csv(tmp_path / "tables/results_test.csv")
    assert {"train_mean", "train_median"} <= set(res.model)
    assert (tmp_path / "ledger.jsonl").exists()

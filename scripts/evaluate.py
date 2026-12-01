"""Evaluate all prediction files ONCE against the test split and write ledger rows. Run only after tagging prereg-v1."""
import argparse
import glob
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from codelens.evaluation.ledger import Ledger
from codelens.evaluation.stats import (
    group_bootstrap_ci,
    holm,
    mae,
    paired_group_bootstrap,
    regression_metrics,
    trivial_baselines,
)

ap = argparse.ArgumentParser()
ap.add_argument("--data", default="data/processed/dataset.csv"); ap.add_argument("--preds", required=True)
ap.add_argument("--out", required=True); ap.add_argument("--ledger", required=True)
ap.add_argument("--config", default="configs/experiment.yaml"); ap.add_argument("--split", default="test")
ap.add_argument("--compare", nargs="*", default=["M5:M2", "M2:M1_ridge_features", "M4:M5"], help="A:B pairs (A better if positive)")
a = ap.parse_args()
cfg = yaml.safe_load(open(a.config)); df = pd.read_csv(a.data); truth = df[df.split == a.split].set_index("record_id")
train = df[df.split == "train"]; L = Ledger(a.ledger); Path(a.out).mkdir(parents=True, exist_ok=True)
files = [f for f in glob.glob(f"{a.preds}/**/*_{a.split}_seed*.csv", recursive=True)]
by_model = {}
for f in files:
    p = pd.read_csv(f); by_model.setdefault(p.model_id.iloc[0], []).append((f, p))
table, mean_preds = [], {}
for name, spec in cfg["targets"].items():
    if spec["kind"] != "gaussian": continue          # binomial targets: add Brier/ECE/AUC analogously once controlled data exist
    col, y = f"{name}_mu", truth[spec["col"]].astype(float)
    groups = truth["group"].values
    tb = trivial_baselines(train[spec["col"]].astype(float), y)
    for k, v in tb.items(): table.append({"target": name, "model": k, "seed": "-", **v})
    for m, items in by_model.items():
        per_seed = []
        for f, p in items:
            pr = p.set_index("record_id").loc[y.index, col].values
            per_seed.append(pr); table.append({"target": name, "model": m, "seed": int(p.seed.iloc[0]), **regression_metrics(y.values, pr)})
        mp = np.mean(per_seed, 0); mean_preds[(name, m)] = mp
        ci = group_bootstrap_ci(y.values, mp, groups, mae, seed=0)
        L.record(f"{name}.{m}.mae", ci["point"], items[0][0], a.config, seed=-1, split=a.split, ci=(ci["lo"], ci["hi"]), note="seed-mean prediction")
    pvals = {}
    for pair in a.compare:
        A, B = pair.split(":")
        if (name, A) in mean_preds and (name, B) in mean_preds:
            r = paired_group_bootstrap(y.values, mean_preds[(name, A)], mean_preds[(name, B)], groups, mae, seed=1)
            pvals[f"{name}:{pair}"] = r["p_value"]; table.append({"target": name, "model": f"paired {pair}", "seed": "-", **r})
    for k, v in holm(pvals).items(): table.append({"target": k, "model": "holm", "seed": "-", **v}) if pvals else None
pd.DataFrame(table).to_csv(Path(a.out) / f"results_{a.split}.csv", index=False)
print(f"wrote {len(table)} rows; verify with: python -m codelens.evaluation.ledger {a.ledger}")

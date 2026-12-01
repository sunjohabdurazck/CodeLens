"""M1 variants + trivial baselines on every gaussian target; same prediction-file format as the neural models."""
import argparse
from pathlib import Path

import pandas as pd
import yaml

from codelens.models.baselines import fit_predict_m1

ap = argparse.ArgumentParser()
ap.add_argument("--data", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--config", default="configs/experiment.yaml")
a = ap.parse_args()
cfg = yaml.safe_load(open(a.config)); df = pd.read_csv(a.data)
train = df[df.split == "train"]
for variant in ("ridge_features", "gbm_features", "tfidf_ridge"):
    for split in ("val", "test"):
        te = df[df.split == split]; res = te[["record_id"]].copy(); res["model_id"], res["seed"] = f"M1_{variant}", 0
        for name, spec in cfg["targets"].items():
            if spec["kind"] != "gaussian": continue
            res[f"{name}_mu"] = fit_predict_m1(train.prompt, train[spec["col"]].astype(float), te.prompt, variant)
        Path(a.out, f"M1_{variant}").mkdir(parents=True, exist_ok=True)
        res.to_csv(Path(a.out, f"M1_{variant}", f"M1_{variant}_{split}_seed0.csv"), index=False)
print("done")

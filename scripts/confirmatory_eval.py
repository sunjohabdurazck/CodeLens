"""Frozen confirmatory evaluation (tag prereg-v2). Runs ONCE, only after the tag exists."""
import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline

from codelens.evaluation.ledger import Ledger
from codelens.evaluation.stats import group_bootstrap_ci, holm, paired_group_bootstrap

TAG = "prereg-v2"
CFG = "configs/frozen_confirmatory.yaml"
MANIFEST = "docs/confirmatory_manifest.json"
FROZEN = [CFG, "scripts/confirmatory_eval.py", "docs/PREREGISTRATION.md", MANIFEST]


def git(*args):
    return subprocess.run(["git", *args], capture_output=True, text=True)


def guard():
    ref = git("rev-parse", "-q", "--verify", f"refs/tags/{TAG}").stdout.strip()
    if not ref:
        sys.exit(f"Refusing to run: git tag {TAG} not found.")
    for f in FROZEN:
        if git("cat-file", "-e", f"{TAG}:{f}").returncode != 0:
            sys.exit(f"Refusing to run: {f} is not part of tag {TAG}.")
    if git("diff", "--quiet", TAG, "--", *FROZEN).returncode != 0:
        sys.exit(f"Refusing to run: a frozen file differs from tag {TAG}.")
    return ref


def auc(y, p):
    return roc_auc_score(y, p) if len(set(y)) == 2 else float("nan")


def make_model(cfg):
    t, lr = cfg["tfidf"], cfg["logreg"]
    return make_pipeline(
        TfidfVectorizer(ngram_range=tuple(t["ngram_range"]), min_df=t["min_df"], sublinear_tf=t["sublinear_tf"]),
        LogisticRegression(C=lr["C"], class_weight=lr["class_weight"], max_iter=lr["max_iter"]),
    )


def bandit_sets(df):
    return [set(json.loads(s)) for s in df.bandit_tests]


def main():
    tag_sha = guard()
    cfg = yaml.safe_load(open(CFG))
    manifest = json.load(open(MANIFEST))
    digest = hashlib.sha256(Path(cfg["confirm_data"]).read_bytes()).hexdigest()
    if digest != manifest["sha256"]:
        sys.exit("Refusing to run: confirmatory data does not match the frozen manifest hash.")
    train, test = pd.read_csv(cfg["train_data"]), pd.read_csv(cfg["confirm_data"])
    kw_re = re.compile(cfg["keyword_regex"])
    n_boot, seed = cfg["n_boot"], cfg["seed"]

    s_tr, s_te = bandit_sets(train), bandit_sets(test)
    y_tr = np.array([len(s) > 0 for s in s_tr], int)
    y_te = np.array([len(s) > 0 for s in s_te], int)
    keep_tr = np.array([s != {"B113"} for s in s_tr])
    keep_te = np.array([s != {"B113"} for s in s_te])
    n_tr = np.array([len(s - {"B113"}) > 0 for s in s_tr], int)
    n_te = np.array([len(s - {"B113"}) > 0 for s in s_te], int)
    x_tr, x_te = train.prompt.values, test.prompt.values

    p_any = make_model(cfg).fit(x_tr, y_tr).predict_proba(x_te)[:, 1]
    p_nob = make_model(cfg).fit(x_tr[keep_tr], n_tr[keep_tr]).predict_proba(x_te)[:, 1]
    kw = np.array([len(kw_re.findall(s.lower())) for s in x_te], float)
    groups = test.group.tolist()

    def report(name, mask, y, p):
        idx = np.where(mask)[0]
        g = [groups[k] for k in idx]
        ci = group_bootstrap_ci(y[idx], p[idx], g, auc, n_boot=n_boot, seed=seed)
        kc = group_bootstrap_ci(y[idx], kw[idx], g, auc, n_boot=n_boot, seed=seed)
        pc = paired_group_bootstrap(y[idx], p[idx], kw[idx], g, auc, higher_is_better=True, n_boot=n_boot, seed=seed)
        print(
            f"{name}: n={len(idx)} pos={int(y[idx].sum())} "
            f"AUC tfidf={ci['point']:.3f} [{ci['lo']:.3f},{ci['hi']:.3f}] "
            f"keyword={kc['point']:.3f} [{kc['lo']:.3f},{kc['hi']:.3f}] "
            f"diff={pc['diff_A_better_positive']:+.3f} [{pc['lo']:+.3f},{pc['hi']:+.3f}] p={pc['p_value']:.3f}"
        )
        return ci, kc, pc

    ci1, kc1, pc1 = report("any finding", np.ones(len(test), bool), y_te, p_any)
    ci2, kc2, pc2 = report("excluding B113-only", keep_te, n_te, p_nob)
    print("H1 (AUC lower bound > 0.5):", "SUPPORTED" if ci1["lo"] > 0.5 else "NOT SUPPORTED")
    print("Holm over H2,H3:", holm({"H2": pc1["p_value"], "H3": pc2["p_value"]}))

    out = Path("results/confirmatory")
    out.mkdir(parents=True, exist_ok=True)
    preds = pd.DataFrame({"record_id": test.record_id, "p_tfidf_any": p_any, "p_tfidf_nob": p_nob, "kw_count": kw})
    preds.to_csv(out / "preds.csv", index=False)
    ledger = Ledger("results/ledger.jsonl")
    for name, c in [("confirm.any.auc_tfidf", ci1), ("confirm.any.auc_keyword", kc1),
                    ("confirm.nob.auc_tfidf", ci2), ("confirm.nob.auc_keyword", kc2)]:
        ledger.record(name, c["point"], str(out / "preds.csv"), CFG, seed=seed, split="confirmatory",
                      ci=(c["lo"], c["hi"]), note=f"tag {TAG} {tag_sha}")


if __name__ == "__main__":
    main()

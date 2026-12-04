"""Frozen confirmatory evaluation on WildChat sample C (tag prereg-v3). Runs ONCE, only after the tag exists."""
import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score

from codelens.evaluation.ledger import Ledger
from codelens.evaluation.stats import (
    expected_calibration_error,
    group_bootstrap_ci,
    holm,
    paired_group_bootstrap,
)

TAG = "prereg-v3"
CFG = "configs/frozen_confirmatory_c.yaml"
MANIFEST = "docs/confirmatory_c_manifest.json"
FROZEN = [CFG, "scripts/confirmatory_eval_c.py", "docs/PREREGISTRATION.md", MANIFEST]


def git(*args):
    return subprocess.run(["git", *args], capture_output=True, text=True, check=False)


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


def bandit_sets(df):
    return [set(json.loads(s)) for s in df.bandit_tests]


def log_len(texts):
    return np.log1p(np.array([[len(s)] for s in texts], float))


def design(cfg, train_text, test_text, use_char):
    w = cfg["word"]
    word = TfidfVectorizer(ngram_range=tuple(w["ngram_range"]), min_df=w["min_df"], sublinear_tf=w["sublinear_tf"])
    xtr, xte = word.fit_transform(train_text), word.transform(test_text)
    if not use_char:
        return xtr, xte
    c = cfg["char"]
    char = TfidfVectorizer(
        analyzer=c["analyzer"], ngram_range=tuple(c["ngram_range"]), min_df=c["min_df"], sublinear_tf=c["sublinear_tf"]
    )
    return hstack([xtr, char.fit_transform(train_text)]).tocsr(), hstack([xte, char.transform(test_text)]).tocsr()


def main():
    tag_sha = guard()
    cfg = yaml.safe_load(Path(CFG).read_text())
    manifest = json.loads(Path(MANIFEST).read_text())
    if hashlib.sha256(Path(cfg["confirm_data"]).read_bytes()).hexdigest() != manifest["sha256"]:
        sys.exit("Refusing to run: confirmatory data does not match the frozen manifest hash.")
    train = pd.concat([pd.read_csv(p) for p in cfg["train_data"]], ignore_index=True)
    test = pd.read_csv(cfg["confirm_data"])
    sets_tr, sets_te = bandit_sets(train), bandit_sets(test)
    y_tr = np.array([len(s) > 0 for s in sets_tr], int)
    y_te = np.array([len(s) > 0 for s in sets_te], int)
    x_tr, x_te = train.prompt.values, test.prompt.values
    lr = cfg["logreg"]

    xtr, xte = design(cfg, x_tr, x_te, True)
    p_primary = LogisticRegression(C=lr["C"], max_iter=lr["max_iter"]).fit(xtr, y_tr).predict_proba(xte)[:, 1]
    xtr_w, xte_w = design(cfg, x_tr, x_te, False)
    previous = LogisticRegression(C=lr["C"], max_iter=lr["max_iter"], class_weight="balanced")
    p_prev = previous.fit(xtr_w, y_tr).predict_proba(xte_w)[:, 1]
    p_len = LogisticRegression().fit(log_len(x_tr), y_tr).predict_proba(log_len(x_te))[:, 1]
    kw_re = re.compile(cfg["keyword_regex"])
    kw = np.array([len(kw_re.findall(s.lower())) for s in x_te], float)
    scores = {"primary": p_primary, "previous_word": p_prev, "length": p_len, "keyword": kw}

    groups = test.group.tolist()
    n_boot, seed = cfg["n_boot"], cfg["seed"]
    print(f"n={len(y_te)} positives={int(y_te.sum())} base rate={y_te.mean():.3f}")
    ci = {}
    for name, p in scores.items():
        ci[name] = group_bootstrap_ci(y_te, p, groups, auc, n_boot=n_boot, seed=seed)
        print(f"AUC {name:14s} {ci[name]['point']:.3f} [{ci[name]['lo']:.3f}, {ci[name]['hi']:.3f}]")
    print("H1 (primary AUC lower bound > hurdle):",
          "SUPPORTED" if ci["primary"]["lo"] > cfg["hurdle_auc"] else "NOT SUPPORTED")

    pvals = {}
    for label, other in (("H2a keyword", "keyword"), ("H2b length", "length"), ("H3 previous_word", "previous_word")):
        r = paired_group_bootstrap(y_te, p_primary, scores[other], groups, auc,
                                   higher_is_better=True, n_boot=n_boot, seed=seed)
        pvals[label] = r["p_value"]
        print(f"{label}: diff {r['diff_A_better_positive']:+.3f} [{r['lo']:+.3f}, {r['hi']:+.3f}] p={r['p_value']:.3f}")
    print("Holm:", holm(pvals))

    print("\nDescriptive (no hypothesis tests)")
    base = float(y_tr.mean())
    ece = expected_calibration_error(p_primary, y_te)["ece"]
    print(f"Brier primary={brier_score_loss(y_te, p_primary):.3f} "
          f"constant-baseline={brier_score_loss(y_te, np.full(len(y_te), base)):.3f} ECE={ece:.3f}")
    order = np.argsort(-p_primary)
    for frac in cfg["top_fracs"]:
        top = order[: int(frac * len(y_te))]
        print(f"top {int(frac * 100)}%: precision {y_te[top].mean():.3f} recall {y_te[top].sum() / y_te.sum():.3f}")
    flagged = np.zeros(len(y_te), bool)
    flagged[order[: int(0.2 * len(y_te))]] = True
    counts = {}
    for s in sets_te:
        for rule in s:
            counts[rule] = counts.get(rule, 0) + 1
    for rule, n in sorted(counts.items(), key=lambda kv: -kv[1]):
        if n >= 20:
            has = np.array([rule in s for s in sets_te])
            print(f"rule {rule}: n={n} recall at top 20% = {flagged[has].mean():.3f}")
    keep = np.array([s != {"B113"} for s in sets_te])
    y_nob = np.array([len(s - {"B113"}) > 0 for s in sets_te], int)
    idx = np.where(keep)[0]
    g_keep = [groups[i] for i in idx]
    for name in ("primary", "keyword"):
        c = group_bootstrap_ci(y_nob[idx], scores[name][idx], g_keep, auc, n_boot=n_boot, seed=seed)
        print(f"excluding B113-only, AUC {name}: {c['point']:.3f} [{c['lo']:.3f}, {c['hi']:.3f}]")

    out = Path("results/confirmatory_c")
    out.mkdir(parents=True, exist_ok=True)
    preds = pd.DataFrame({"record_id": test.record_id, "p_primary": p_primary, "p_previous_word": p_prev,
                          "p_length": p_len, "kw_count": kw})
    preds.to_csv(out / "preds.csv", index=False)
    ledger = Ledger("results/ledger.jsonl")
    for name, c in ci.items():
        ledger.record(f"confirm_c.auc.{name}", c["point"], str(out / "preds.csv"), CFG, seed=seed,
                      split="confirmatory_c", ci=(c["lo"], c["hi"]), note=f"tag {TAG} {tag_sha}")


if __name__ == "__main__":
    main()

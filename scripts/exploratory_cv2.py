"""Exploratory (not preregistered): word vs word+char TF-IDF, leak-free vectorizers, calibration, breakdowns."""
import json

import numpy as np
import pandas as pd
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

from codelens.data.split import repeated_group_kfold
from codelens.evaluation.stats import expected_calibration_error, group_bootstrap_ci, paired_group_bootstrap


def auc(y, p):
    return roc_auc_score(y, p) if len(set(y)) == 2 else float("nan")


def feats(kind, tr_text, te_text):
    word = TfidfVectorizer(ngram_range=(1, 2), min_df=3, sublinear_tf=True)
    xtr, xte = word.fit_transform(tr_text), word.transform(te_text)
    if kind == "word":
        return xtr, xte
    char = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=3, sublinear_tf=True)
    return hstack([xtr, char.fit_transform(tr_text)]).tocsr(), hstack([xte, char.transform(te_text)]).tocsr()


def oof(kind, y, text, groups, repeats=3):
    total, count = np.zeros(len(y)), np.zeros(len(y))
    for _, _, tr, te in repeated_group_kfold(groups, k=5, repeats=repeats, seed=13):
        xtr, xte = feats(kind, text[tr], text[te])
        model = LogisticRegression(C=1.0, max_iter=2000).fit(xtr, y[tr])
        total[te] += model.predict_proba(xte)[:, 1]
        count[te] += 1
    return total / count


def main():
    a = pd.read_csv("data/processed/dataset.csv")
    a = a[a.split != "test"]
    b = pd.read_csv("data/processed_b/confirmatory.csv").assign(group=lambda d: d.group + 1_000_000)
    df = pd.concat([a, b], ignore_index=True)
    text, groups = df.prompt.values, df.group.tolist()
    sets = [set(json.loads(s)) for s in df.bandit_tests]
    y = np.array([len(s) > 0 for s in sets], int)
    base = y.mean()
    print(f"EXPLORATORY: n={len(y)} positives={int(y.sum())} base rate={base:.3f} base-rate Brier={base * (1 - base):.3f}")

    preds = {}
    for kind in ("word", "word+char"):
        p = oof(kind, y, text, groups)
        preds[kind] = p
        c = group_bootstrap_ci(y, p, groups, auc, n_boot=500, seed=1)
        ece = expected_calibration_error(p, y)["ece"]
        print(f"{kind:10s} AUC {c['point']:.3f} [{c['lo']:.3f}, {c['hi']:.3f}]  PR-AUC {average_precision_score(y, p):.3f}"
              f"  Brier {brier_score_loss(y, p):.3f}  ECE {ece:.3f}")
    r = paired_group_bootstrap(y, preds["word+char"], preds["word"], groups, auc, higher_is_better=True, n_boot=1000, seed=2)
    print(f"word+char minus word, AUC: {r['diff_A_better_positive']:+.3f} [{r['lo']:+.3f}, {r['hi']:+.3f}]")

    p = preds["word+char"]
    order = np.argsort(-p)
    print("\nPrecision when flagging the top-scoring prompts (rank-based, no threshold tuning)")
    for frac in (0.1, 0.2, 0.3):
        k = int(frac * len(y))
        print(f"  top {int(frac * 100)}%: precision {y[order[:k]].mean():.3f}  recall {y[order[:k]].sum() / y.sum():.3f}")

    flagged = np.zeros(len(y), bool)
    flagged[order[: int(0.2 * len(y))]] = True
    counts = {}
    for s in sets:
        for rule in s:
            counts[rule] = counts.get(rule, 0) + 1
    print("\nRecall by Bandit rule when flagging the top 20% (rules with >= 20 positives)")
    for rule, n in sorted(counts.items(), key=lambda kv: -kv[1]):
        if n >= 20:
            has = np.array([rule in s for s in sets])
            print(f"  {rule}: n={n:3d}  recall {flagged[has].mean():.3f}")

    print("\nAUC by task type (any finding)")
    for task, idx in df.groupby("task_type").indices.items():
        if len(idx) >= 100 and 20 <= y[idx].sum() <= len(idx) - 20:
            c = group_bootstrap_ci(y[idx], p[idx], [groups[i] for i in idx], auc, n_boot=300, seed=3)
            print(f"  {task:20s} n={len(idx):4d} pos={int(y[idx].sum()):3d}  AUC {c['point']:.3f} [{c['lo']:.3f}, {c['hi']:.3f}]")


if __name__ == "__main__":
    main()

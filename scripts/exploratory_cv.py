"""Exploratory cross-validated analysis on sample A (train+val) and sample B. NOT preregistered."""
import json
import re

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from codelens.data.split import repeated_group_kfold
from codelens.evaluation.stats import group_bootstrap_ci, paired_group_bootstrap

KW = re.compile(r"\b(http|https|url|api|request|requests|website|web|scrape|download|fetch|endpoint)\b")


def auc(y, p):
    return roc_auc_score(y, p) if len(set(y)) == 2 else float("nan")


def f_tfidf(train_text, test_text):
    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=3, sublinear_tf=True)
    return vec.fit_transform(train_text), vec.transform(test_text)


def kw_counts(texts):
    return np.array([[len(KW.findall(s.lower()))] for s in texts], float)


def log_len(texts):
    return np.log1p(np.array([[len(s)] for s in texts], float))


def f_kw(train_text, test_text):
    return kw_counts(train_text), kw_counts(test_text)


def f_len(train_text, test_text):
    return log_len(train_text), log_len(test_text)


def f_combo(train_text, test_text):
    xtr, xte = f_tfidf(train_text, test_text)
    extra_tr = csr_matrix(np.hstack([kw_counts(train_text), log_len(train_text)]))
    extra_te = csr_matrix(np.hstack([kw_counts(test_text), log_len(test_text)]))
    return hstack([xtr, extra_tr]).tocsr(), hstack([xte, extra_te]).tocsr()


def oof(feature_fn, y, text, groups, repeats=5):
    total = np.zeros(len(y))
    count = np.zeros(len(y))
    for _, _, tr, te in repeated_group_kfold(groups, k=5, repeats=repeats, seed=13):
        xtr, xte = feature_fn(text[tr], text[te])
        model = LogisticRegression(class_weight="balanced", max_iter=2000, C=1.0).fit(xtr, y[tr])
        total[te] += model.predict_proba(xte)[:, 1]
        count[te] += 1
    return total / count


def main():
    a = pd.read_csv("data/processed/dataset.csv")
    a = a[a.split != "test"]
    b = pd.read_csv("data/processed_b/confirmatory.csv")
    b = b.assign(group=b.group + 1_000_000)
    df = pd.concat([a, b], ignore_index=True)
    text = df.prompt.values
    groups = df.group.tolist()
    sets = [set(json.loads(s)) for s in df.bandit_tests]
    y_any = np.array([len(s) > 0 for s in sets], int)
    print(f"EXPLORATORY (not preregistered): n={len(df)} groups={len(set(groups))} positives={int(y_any.sum())}")

    feats = {"TF-IDF": f_tfidf, "keyword count": f_kw, "log length": f_len, "TF-IDF+kw+length": f_combo}
    preds = {}
    print("\nOOF AUC, any finding (5-fold grouped CV x 5 repeats, group-bootstrap 95% CI)")
    for name, fn in feats.items():
        preds[name] = oof(fn, y_any, text, groups)
        c = group_bootstrap_ci(y_any, preds[name], groups, auc, n_boot=500, seed=1)
        print(f"  {name:20s} {c['point']:.3f} [{c['lo']:.3f}, {c['hi']:.3f}]")

    print("\nPaired difference, TF-IDF minus other (positive = TF-IDF better)")
    for other in ["keyword count", "log length", "TF-IDF+kw+length"]:
        r = paired_group_bootstrap(y_any, preds["TF-IDF"], preds[other], groups, auc,
                                   higher_is_better=True, n_boot=1000, seed=2)
        print(f"  vs {other:18s} {r['diff_A_better_positive']:+.3f} [{r['lo']:+.3f}, {r['hi']:+.3f}]")

    order = np.argsort(-preds["TF-IDF"])
    print("\nLift when flagging the highest-scoring prompts")
    for frac in (0.1, 0.2):
        k = int(frac * len(y_any))
        prec = y_any[order[:k]].mean()
        print(f"  top {int(frac * 100)}%: precision {prec:.3f} vs base rate {y_any.mean():.3f} (lift {prec / y_any.mean():.2f}x)")

    counts = {}
    for s in sets:
        for rule in s:
            counts[rule] = counts.get(rule, 0) + 1
    print("\nPer-rule AUC of the any-finding TF-IDF model (rules with >= 20 positives)")
    for rule, n in sorted(counts.items(), key=lambda kv: -kv[1]):
        if n < 20:
            continue
        y_rule = np.array([rule in s for s in sets], int)
        c = group_bootstrap_ci(y_rule, preds["TF-IDF"], groups, auc, n_boot=500, seed=3)
        print(f"  {rule}: n={n:3d}  AUC {c['point']:.3f} [{c['lo']:.3f}, {c['hi']:.3f}]")

    keep = np.array([s != {"B113"} for s in sets])
    y_nob = np.array([len(s - {"B113"}) > 0 for s in sets], int)[keep]
    text_k = text[keep]
    groups_k = [g for g, kept in zip(groups, keep) if kept]
    print("\nExcluding records whose only finding is B113")
    for name in ["TF-IDF", "keyword count", "log length"]:
        p = oof(feats[name], y_nob, text_k, groups_k)
        c = group_bootstrap_ci(y_nob, p, groups_k, auc, n_boot=500, seed=4)
        print(f"  {name:20s} {c['point']:.3f} [{c['lo']:.3f}, {c['hi']:.3f}]")


if __name__ == "__main__":
    main()

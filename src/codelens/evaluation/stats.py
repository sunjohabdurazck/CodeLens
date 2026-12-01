"""Evaluation statistics. Everything here is group-aware: several generations/rows sharing a prompt (or
any leakage group) are NOT independent, so uncertainty is estimated by resampling *groups*.

The original ``metrics.py`` returned point estimates on n=12 with no CI, no trivial baseline and
NaN-prone correlations on near-constant predictions (the reported M5 predictions span only
2.42-2.74, std 0.107). With n=12 the Fisher-z 95% CI of the reported M4 Pearson r=0.62 is [0.07, 0.88]
and of M5 r=0.27 is [-0.36, 0.73]: the data cannot distinguish M4, M5, or "no signal".
"""
from __future__ import annotations

import math
from collections.abc import Callable, Sequence

import numpy as np
from scipy import stats as sps


# ------------------------------------------------------------------ point metrics -------------
def regression_metrics(y, p) -> dict:
    y, p = np.asarray(y, float), np.asarray(p, float)
    err = p - y
    ss_res, ss_tot = float(np.sum(err ** 2)), float(np.sum((y - y.mean()) ** 2))
    const = np.ptp(p) < 1e-12 or np.ptp(y) < 1e-12  # correlations undefined on constant input
    return {
        "n": len(y),
        "mae": float(np.mean(np.abs(err))),
        "rmse": float(np.sqrt(np.mean(err ** 2))),
        "r2": float(1 - ss_res / ss_tot) if ss_tot > 0 else float("nan"),
        "pearson": float("nan") if const else float(sps.pearsonr(y, p)[0]),
        "spearman": float("nan") if const else float(sps.spearmanr(y, p)[0]),
    }


def classification_metrics(y_true, score, threshold: float = 0.5) -> dict:
    from sklearn.metrics import (
        average_precision_score,
        f1_score,
        precision_score,
        recall_score,
        roc_auc_score,
    )
    y_true, score = np.asarray(y_true).astype(int), np.asarray(score, float)
    hard = (score >= threshold).astype(int)
    out = {"n": len(y_true), "prevalence": float(y_true.mean())}
    if len(set(y_true)) == 2:
        out.update(roc_auc=float(roc_auc_score(y_true, score)), pr_auc=float(average_precision_score(y_true, score)))
    out.update(precision=float(precision_score(y_true, hard, zero_division=0)),
               recall=float(recall_score(y_true, hard, zero_division=0)),
               f1=float(f1_score(y_true, hard, zero_division=0)))
    return out


def trivial_baselines(y_train, y_test) -> dict:
    """Any learned model must beat these; the original report had no such row."""
    y_train = np.asarray(y_train, float)
    return {"train_mean": regression_metrics(y_test, np.full(len(y_test), y_train.mean())),
            "train_median": regression_metrics(y_test, np.full(len(y_test), np.median(y_train)))}


# ------------------------------------------------------------------ bootstrap ------------------
def _group_index(groups: Sequence) -> list[np.ndarray]:
    idx: dict = {}
    for i, g in enumerate(groups):
        idx.setdefault(g, []).append(i)
    return [np.array(v) for v in idx.values()]


def _resample(gidx: list[np.ndarray], rng: np.random.RandomState) -> np.ndarray:
    pick = rng.randint(0, len(gidx), size=len(gidx))
    return np.concatenate([gidx[k] for k in pick])


def group_bootstrap_ci(y, p, groups, metric: Callable[[np.ndarray, np.ndarray], float],
                       n_boot: int = 2000, alpha: float = 0.05, seed: int = 0) -> dict:
    y, p = np.asarray(y, float), np.asarray(p, float)
    gidx, rng = _group_index(groups), np.random.RandomState(seed)
    point = metric(y, p)
    vals = []
    for _ in range(n_boot):
        s = _resample(gidx, rng)
        v = metric(y[s], p[s])
        if not math.isnan(v):
            vals.append(v)
    lo, hi = np.percentile(vals, [100 * alpha / 2, 100 * (1 - alpha / 2)]) if vals else (float("nan"),) * 2
    return {"point": float(point), "lo": float(lo), "hi": float(hi), "n_boot_valid": len(vals), "n_groups": len(gidx)}


def paired_group_bootstrap(y, p_a, p_b, groups, metric: Callable, higher_is_better: bool = False,
                           n_boot: int = 5000, seed: int = 0) -> dict:
    """Paired comparison of model A vs B on identical rows. diff = metric(A) - metric(B), oriented so that
    positive means A is better. ``p_value`` is the bootstrap two-sided sign p-value (approximate; report
    together with the CI and apply ``holm`` across the planned comparisons)."""
    y, p_a, p_b = (np.asarray(v, float) for v in (y, p_a, p_b))
    sign = 1.0 if higher_is_better else -1.0
    gidx, rng = _group_index(groups), np.random.RandomState(seed)
    point = sign * (metric(y, p_a) - metric(y, p_b))
    diffs = []
    for _ in range(n_boot):
        s = _resample(gidx, rng)
        d = sign * (metric(y[s], p_a[s]) - metric(y[s], p_b[s]))
        if not math.isnan(d):
            diffs.append(d)
    diffs = np.asarray(diffs)
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    p = 2 * min((diffs <= 0).mean(), (diffs >= 0).mean())
    return {"diff_A_better_positive": float(point), "lo": float(lo), "hi": float(hi), "p_value": float(min(1.0, max(p, 1 / (len(diffs) + 1)))),
            "n_groups": len(gidx)}


def holm(pvals: dict[str, float], alpha: float = 0.05) -> dict[str, dict]:
    """Holm-Bonferroni step-down. Returns adjusted p and rejection flag per named comparison."""
    items = sorted(pvals.items(), key=lambda kv: kv[1])
    m, out, running = len(items), {}, 0.0
    for rank, (name, p) in enumerate(items):
        adj = min(1.0, (m - rank) * p)
        running = max(running, adj)  # enforce monotonicity
        out[name] = {"p_raw": p, "p_adj": running, "reject": running < alpha}
    return out


def mae(y, p):
    return float(np.mean(np.abs(np.asarray(y) - np.asarray(p))))


def spearman(y, p):
    return float("nan") if np.ptp(p) < 1e-12 else float(sps.spearmanr(y, p)[0])


# ------------------------------------------------------------------ power / sample size --------
def n_paired_difference(delta: float, sd_diff: float, alpha: float = 0.05, power: float = 0.8) -> int:
    """Samples (independent groups) to detect mean paired difference ``delta`` in per-item loss, given the SD of
    the per-item loss difference. Normal approximation of the paired t-test. ``sd_diff`` must come from a PILOT
    (estimate it with ``pilot_sd_of_loss_difference``), never be guessed."""
    z = sps.norm.ppf(1 - alpha / 2) + sps.norm.ppf(power)
    return int(math.ceil((z * sd_diff / delta) ** 2))


def n_for_correlation(r: float, alpha: float = 0.05, power: float = 0.8) -> int:
    """n to detect a true correlation ``r`` against 0 (Fisher z)."""
    z = sps.norm.ppf(1 - alpha / 2) + sps.norm.ppf(power)
    return int(math.ceil((z / np.arctanh(r)) ** 2 + 3))


def correlation_ci_halfwidth(r: float, n: int, alpha: float = 0.05) -> tuple[float, float]:
    se = 1 / math.sqrt(n - 3)
    zc = sps.norm.ppf(1 - alpha / 2)
    return float(np.tanh(np.arctanh(r) - zc * se)), float(np.tanh(np.arctanh(r) + zc * se))


def pilot_sd_of_loss_difference(y, p_a, p_b) -> float:
    d = np.abs(np.asarray(y) - np.asarray(p_a)) - np.abs(np.asarray(y) - np.asarray(p_b))
    return float(np.std(d, ddof=1))


# ------------------------------------------------------------------ calibration ----------------
def expected_calibration_error(prob, y_bin, n_bins: int = 10) -> dict:
    prob, y_bin = np.asarray(prob, float), np.asarray(y_bin, float)
    bins = np.minimum((prob * n_bins).astype(int), n_bins - 1)
    ece, rows = 0.0, []
    for b in range(n_bins):
        m = bins == b
        if m.any():
            conf, acc = prob[m].mean(), y_bin[m].mean()
            ece += m.mean() * abs(conf - acc)
            rows.append({"bin": b, "n": int(m.sum()), "mean_pred": float(conf), "frac_pos": float(acc)})
    brier = float(np.mean((prob - y_bin) ** 2))
    return {"ece": float(ece), "brier": brier, "bins": rows}


def interval_coverage(y, mu, sigma, level: float = 0.9) -> dict:
    """Coverage of Gaussian prediction intervals (for models that output a mean and a variance).
    Well calibrated => empirical coverage ~= nominal level. Also reports mean width (sharpness)."""
    y, mu, sigma = (np.asarray(v, float) for v in (y, mu, sigma))
    z = sps.norm.ppf(0.5 + level / 2)
    inside = np.abs(y - mu) <= z * sigma
    return {"nominal": level, "coverage": float(inside.mean()), "mean_width": float(np.mean(2 * z * sigma))}

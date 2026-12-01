"""Human-evaluation utilities: inter-annotator agreement and validation of automated metrics.

Protocol (see docs/HUMAN_ANNOTATION_RUBRIC.md): >=2 independent annotators (3 preferred), blind to model
predictions and to each other, rate each snippet on correctness, readability, maintainability, security (1-5
ordinal) after a calibration round on 20 items that is *excluded* from analysis.
"""
from __future__ import annotations

from itertools import combinations
from typing import Optional, Sequence

import numpy as np
from scipy import stats as sps
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import GroupKFold, cross_val_predict


def cohen_kappa(a: Sequence[int], b: Sequence[int], weights: Optional[str] = "quadratic") -> float:
    """Weighted kappa for ordinal ratings (quadratic by default); pass weights=None for nominal."""
    from sklearn.metrics import cohen_kappa_score
    return float(cohen_kappa_score(a, b, weights=weights))


def krippendorff_alpha_interval(ratings: np.ndarray) -> float:
    """Krippendorff's alpha, interval metric. ``ratings`` is (n_raters, n_items) with ``np.nan`` for missing.
    Use the ordinal/nominal variants from the ``krippendorff`` package if you prefer; this implementation
    exists so the number can be audited without a dependency."""
    R = np.asarray(ratings, float)
    n_items = R.shape[1]
    d_obs, n_pairable = 0.0, 0
    pooled = []
    for u in range(n_items):
        v = R[:, u][~np.isnan(R[:, u])]
        m = len(v)
        if m < 2:
            continue
        n_pairable += m
        pooled.extend(v.tolist())
        d_obs += sum((x - y) ** 2 for x, y in combinations(v, 2)) * 2 / (m - 1)  # ordered pairs / (m-1)
    if n_pairable < 2:
        return float("nan")
    pooled = np.asarray(pooled)
    d_exp = np.sum((pooled[:, None] - pooled[None, :]) ** 2) / (n_pairable - 1)
    if d_exp == 0:
        return 1.0
    return float(1.0 - (d_obs) / d_exp)


def pairwise_agreement(ratings: np.ndarray) -> dict:
    """Weighted kappa for every rater pair + alpha, for one rubric dimension."""
    R = np.asarray(ratings, float)
    out = {"alpha_interval": krippendorff_alpha_interval(R), "pairs": {}}
    for i, j in combinations(range(R.shape[0]), 2):
        ok = ~np.isnan(R[i]) & ~np.isnan(R[j])
        if ok.sum() >= 5:
            out["pairs"][f"{i}-{j}"] = cohen_kappa(R[i, ok].astype(int), R[j, ok].astype(int))
    return out


def validate_metric_against_humans(auto: Sequence[float], human_mean: Sequence[float]) -> dict:
    """Spearman + Kendall tau between an automated dimension and the mean human rating."""
    a, h = np.asarray(auto, float), np.asarray(human_mean, float)
    ok = ~np.isnan(a) & ~np.isnan(h)
    rho, p_rho = sps.spearmanr(a[ok], h[ok])
    tau, p_tau = sps.kendalltau(a[ok], h[ok])
    return {"n": int(ok.sum()), "spearman": float(rho), "spearman_p": float(p_rho), "kendall_tau": float(tau)}


def fit_composite(dim_matrix: np.ndarray, human_mean: np.ndarray, groups: Sequence, seed: int = 0) -> dict:
    """Derive a composite *experimentally* instead of hand-picking weights: ridge regression of the human rating on
    standardised automated dimensions, evaluated with GROUP cross-validation. Adopt the composite only if its
    cross-validated Spearman beats the best single dimension (report both)."""
    X = (dim_matrix - np.nanmean(dim_matrix, 0)) / (np.nanstd(dim_matrix, 0) + 1e-9)
    X = np.nan_to_num(X)
    k = min(5, len(set(groups)))
    pred = cross_val_predict(RidgeCV(alphas=np.logspace(-2, 3, 12)), X, human_mean, cv=GroupKFold(n_splits=k), groups=groups)
    single = [float(sps.spearmanr(X[:, j], human_mean)[0]) for j in range(X.shape[1])]
    model = RidgeCV(alphas=np.logspace(-2, 3, 12)).fit(X, human_mean)
    return {"cv_spearman_composite": float(sps.spearmanr(pred, human_mean)[0]),
            "best_single_spearman_abs": float(np.nanmax(np.abs(single))),
            "weights_standardised": model.coef_.tolist()}

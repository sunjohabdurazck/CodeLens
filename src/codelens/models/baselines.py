"""M1 (traditional-ML baseline) and trivial baselines - fixed.

Original ``run_m1`` bugs (all reproduced in results/metrics/predictions.json: M1 predictions range -108.4 .. 27.3
for a 0-10 target, MAE 14.97, RMSE 33.94):

1. It ran ``cross_val_predict`` on the *test* CSV itself (12 rows, 5-fold). M1 never saw the train split, so it was
   fit on <=10 rows per fold and then compared with models trained on 69 rows - not a like-for-like comparison.
2. Features were unscaled (character counts next to booleans) fed to Ridge => wild extrapolation on tiny n.
3. No clipping to the target's valid range; no seeds; no trivial baseline.

Here: fit on TRAIN only, standardise inside a Pipeline, clip to the observed train range, and report
TF-IDF and hand-crafted-feature variants plus a gradient-boosting variant.
"""
from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler

from codelens.features.prompt_features import prompt_feature_vector


class _Clipped:
    def __init__(self, model, lo: float, hi: float):
        self.model, self.lo, self.hi = model, lo, hi

    def predict(self, X):
        return np.clip(self.model.predict(X), self.lo, self.hi)


def featurize(prompts: Sequence[str]) -> np.ndarray:
    return np.vstack([prompt_feature_vector(p) for p in prompts])


def fit_predict_m1(train_prompts, y_train, test_prompts, variant: str = "ridge_features", seed: int = 0) -> np.ndarray:
    y_train = np.asarray(y_train, float)
    lo, hi = float(y_train.min()), float(y_train.max())
    if variant == "ridge_features":
        model = make_pipeline(StandardScaler(), Ridge(alpha=10.0))
        Xtr, Xte = featurize(train_prompts), featurize(test_prompts)
    elif variant == "gbm_features":
        model = GradientBoostingRegressor(n_estimators=200, max_depth=2, learning_rate=0.05, subsample=0.8, random_state=seed)
        Xtr, Xte = featurize(train_prompts), featurize(test_prompts)
    elif variant == "tfidf_ridge":
        model = Pipeline([("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)), ("ridge", Ridge(alpha=3.0))])
        Xtr, Xte = list(train_prompts), list(test_prompts)
    else:
        raise ValueError(variant)
    model.fit(Xtr, y_train)
    return _Clipped(model, lo, hi).predict(Xte)

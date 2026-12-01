"""All data in this file is SYNTHETIC and exists only to test code paths; none of it is a research result."""
import numpy as np
import pytest

from codelens.evaluation.human_validation import krippendorff_alpha_interval, pairwise_agreement
from codelens.evaluation.stats import (correlation_ci_halfwidth, expected_calibration_error, group_bootstrap_ci, holm,
                                       interval_coverage, mae, n_for_correlation, n_paired_difference,
                                       paired_group_bootstrap, regression_metrics, trivial_baselines)
from codelens.models.baselines import fit_predict_m1


def test_m1_predictions_stay_in_target_range_even_on_tiny_train():
    # Original M1 produced -108 and +27 for a 0-10 target.
    prompts = [f"write a function number {i} " + "x" * (i * 40) for i in range(8)]
    y = np.linspace(0, 9.8, 8)
    for variant in ("ridge_features", "gbm_features", "tfidf_ridge"):
        p = fit_predict_m1(prompts, y, ["a" * 5000, "b", "write a function to sort lists with example input"], variant)
        assert p.min() >= y.min() - 1e-9 and p.max() <= y.max() + 1e-9


def test_regression_metrics_handle_constant_predictions():
    m = regression_metrics([1, 2, 3, 4], [2.5] * 4)
    assert np.isnan(m["pearson"]) and np.isnan(m["spearman"]) and m["mae"] == pytest.approx(1.0)


def test_trivial_baseline_matches_hand_computation():
    tb = trivial_baselines([0, 0, 10, 10], [0, 10])
    assert tb["train_mean"]["mae"] == pytest.approx(5.0)


def test_holm_known_example():
    out = holm({"a": 0.01, "b": 0.04, "c": 0.03})
    assert out["a"]["p_adj"] == pytest.approx(0.03) and out["a"]["reject"]
    assert out["c"]["p_adj"] == pytest.approx(0.06) and not out["c"]["reject"]
    assert out["b"]["p_adj"] == pytest.approx(0.06)


def test_group_bootstrap_widens_when_groups_are_few():
    rng = np.random.RandomState(0)
    y = rng.rand(120)
    p = y + rng.randn(120) * 0.2
    many = group_bootstrap_ci(y, p, list(range(120)), mae, n_boot=400, seed=1)
    few = group_bootstrap_ci(y, p, [i // 20 for i in range(120)], mae, n_boot=400, seed=1)  # 6 groups
    assert (few["hi"] - few["lo"]) > (many["hi"] - many["lo"])
    assert many["lo"] <= many["point"] <= many["hi"]


def test_paired_bootstrap_detects_a_real_gap_and_not_a_null():
    rng = np.random.RandomState(1)
    y = rng.rand(300)
    good, bad, same = y + rng.randn(300) * 0.05, y + rng.randn(300) * 0.4, y + rng.randn(300) * 0.4
    groups = list(range(300))
    r = paired_group_bootstrap(y, good, bad, groups, mae, n_boot=500, seed=2)
    assert r["diff_A_better_positive"] > 0 and r["p_value"] < 0.01 and r["lo"] > 0
    null = paired_group_bootstrap(y, bad, same, groups, mae, n_boot=500, seed=2)
    assert null["lo"] < 0 < null["hi"]


def test_power_helpers():
    assert n_paired_difference(delta=1.0, sd_diff=1.0) == 8  # (1.96+0.84)^2 ~ 7.85 -> 8
    assert n_for_correlation(0.3) == 85
    lo, hi = correlation_ci_halfwidth(0.62, 12)
    assert lo == pytest.approx(0.07, abs=0.01) and hi == pytest.approx(0.88, abs=0.01)  # the original n=12 result


def test_calibration_helpers():
    rng = np.random.RandomState(0)
    p = rng.rand(5000)
    y = (rng.rand(5000) < p).astype(int)  # perfectly calibrated by construction
    assert expected_calibration_error(p, y)["ece"] < 0.03
    mu, sigma = np.zeros(5000), np.ones(5000)
    cov = interval_coverage(rng.randn(5000), mu, sigma, 0.9)["coverage"]
    assert cov == pytest.approx(0.9, abs=0.02)


def test_krippendorff_alpha_extremes():
    perfect = np.array([[1, 2, 3, 4, 5, 3], [1, 2, 3, 4, 5, 3]], float)
    assert krippendorff_alpha_interval(perfect) == pytest.approx(1.0)
    rng = np.random.RandomState(3)
    rand = rng.randint(1, 6, size=(2, 400)).astype(float)
    assert abs(krippendorff_alpha_interval(rand)) < 0.1
    assert "alpha_interval" in pairwise_agreement(perfect)

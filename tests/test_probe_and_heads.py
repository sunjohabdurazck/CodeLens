import numpy as np
import pytest

from codelens.models.llm_probe import fit_probe


def test_probe_recovers_signal_on_synthetic_embeddings():
    rng = np.random.RandomState(0)
    w = rng.randn(64)
    X = rng.randn(400, 64)
    y = X @ w * 0.1 + rng.randn(400) * 0.1
    pred = fit_probe(X[:300], y[:300], X[300:])
    assert np.corrcoef(pred, y[300:])[0, 1] > 0.9
    yb = (y > np.median(y)).astype(int)
    prob = fit_probe(X[:300], yb[:300], X[300:], kind="binary")
    assert ((prob > 0.5) == yb[300:]).mean() > 0.8


torch = pytest.importorskip("torch")


def test_binomial_nll_prefers_calibrated_logit_and_uses_n():
    from codelens.models.heads import binomial_nll
    k, n, mask = torch.tensor([3.0]), torch.tensor([10.0]), torch.tensor([1.0])
    good = binomial_nll(torch.tensor([float(np.log(0.3 / 0.7))]), k, n, mask)
    bad = binomial_nll(torch.tensor([3.0]), k, n, mask)
    assert good < bad


def test_masked_targets_do_not_contribute():
    from codelens.models.heads import gaussian_nll
    mu, lv, y = torch.zeros(2), torch.zeros(2), torch.tensor([0.0, 1e6])
    assert float(gaussian_nll(mu, lv, y, torch.tensor([1.0, 0.0]))) == pytest.approx(0.0)


def test_head_shapes():
    from codelens.models.heads import MultiTaskHead
    h = MultiTaskHead(16, {"pass": "binomial", "q": "gaussian"})
    out = h(torch.randn(5, 16))
    assert out["pass"][1] is None and out["q"][1].shape == (5,)

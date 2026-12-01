"""Multi-task heads and losses for *distributional* prompt-level targets (pure torch; no transformers needed).

Why this replaces the single MSE regressor on one ACQP number:
* Pass-rate targets come from k successes out of n repeated generations => Binomial likelihood, which
  uses the evidence (k out of 3 is far less certain than 30 out of 100) and yields calibrated probabilities.
* Continuous quality/maintainability targets use a heteroscedastic Gaussian NLL: the head predicts a mean AND
  a log-variance, so the model can say "this prompt is under-specified, outcomes will vary a lot".
* Missing targets (tool failure, no tests) are masked, never imputed as 0.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

LOGVAR_MIN, LOGVAR_MAX = -6.0, 4.0


class MultiTaskHead(nn.Module):
    def __init__(self, in_dim: int, targets: dict[str, str], hidden: int = 256, dropout: float = 0.1):
        super().__init__()
        self.kinds = dict(targets)
        self.trunk = nn.Sequential(nn.Linear(in_dim, hidden), nn.GELU(), nn.Dropout(dropout))
        self.heads = nn.ModuleDict({n: nn.Linear(hidden, 2 if k == "gaussian" else 1) for n, k in targets.items()})

    def forward(self, h: torch.Tensor) -> dict[str, tuple[torch.Tensor, torch.Tensor | None]]:
        z = self.trunk(h)
        out = {}
        for name, kind in self.kinds.items():
            o = self.heads[name](z)
            out[name] = (o[:, 0], o[:, 1].clamp(LOGVAR_MIN, LOGVAR_MAX)) if kind == "gaussian" else (o[:, 0], None)
        return out


def gaussian_nll(mu, logvar, y, mask):
    per = 0.5 * (logvar + (y - mu) ** 2 * torch.exp(-logvar))
    return (per * mask).sum() / mask.sum().clamp_min(1.0)


def binomial_nll(logit, k, n, mask):
    """Average negative log-likelihood per generation of k successes in n Bernoulli(sigmoid(logit)) trials."""
    per = -(k * F.logsigmoid(logit) + (n - k) * F.logsigmoid(-logit)) / n.clamp_min(1.0)
    return (per * mask).sum() / mask.sum().clamp_min(1.0)


def task_loss(preds, batch_y, kinds, weights=None):
    """``batch_y[name]`` is ``{'y','mask'}`` for gaussian and ``{'k','n','mask'}`` for binomial."""
    total, parts = 0.0, {}
    for name, kind in kinds.items():
        a, b = preds[name]
        t = batch_y[name]
        l = gaussian_nll(a, b, t["y"], t["mask"]) if kind == "gaussian" else binomial_nll(a, t["k"], t["n"], t["mask"])
        parts[name] = float(l.detach())
        total = total + (weights or {}).get(name, 1.0) * l  # equal weights unless the config states otherwise
    return total, parts


def distill_loss(student_preds, teacher, kinds):
    """Soft-target distillation. ``teacher[name]`` = {'mu','mask'} (gaussian) or {'prob','mask'} (binomial).
    Teacher outputs MUST be out-of-fold for the training rows (see training/oof_teacher.py); distilling from
    in-sample teacher predictions just re-injects the hard labels (the original distill.py did this)."""
    total = 0.0
    for name, kind in kinds.items():
        if name not in teacher:
            continue
        a, _ = student_preds[name]
        t = teacher[name]
        if kind == "gaussian":
            l = (((a - t["mu"]) ** 2) * t["mask"]).sum() / t["mask"].sum().clamp_min(1.0)
        else:
            l = (F.binary_cross_entropy_with_logits(a, t["prob"], reduction="none") * t["mask"]).sum() / t["mask"].sum().clamp_min(1.0)
        total = total + l
    return total

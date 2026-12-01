"""M6: frozen decoder-LLM hidden-state probe (strong, compute-cheap alternative).

Motivation (literature, to be read in full and cited properly; see docs/RELATED_WORK.md): recent work reports that
the generator's own hidden state at the last prompt token, captured before any token is generated, carries a
linearly decodable signal about whether the eventual code will be correct. M6 tests that idea on CodeLens's
targets: one forward pass of a frozen open-weight code LLM, cache embeddings, fit a regularised linear probe.
No fine-tuning => fair, cheap, and a strong test of whether the DistilBERT/CodeBERT stack is competitive at all.

``extract_embeddings`` needs torch/transformers + weights (not run in the authoring sandbox).
``fit_probe`` is pure scikit-learn and is unit-tested on synthetic embeddings.
"""
from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegressionCV, RidgeCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def extract_embeddings(prompts: Sequence[str], hf_id: str, cache: str | Path, layer: int = -1, batch_size: int = 8,
                       max_len: int = 1024, chat_template: bool = True) -> np.ndarray:
    """Hidden state of the LAST prompt token (and masked mean) at ``layer``; cached to ``cache`` (.npy)."""
    cache = Path(cache)
    if cache.exists():
        return np.load(cache)
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(hf_id)
    tok.padding_side = "left"  # so position -1 is always the last real prompt token
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(hf_id, torch_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
                                                 output_hidden_states=True).eval()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(dev)
    texts = [tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False, add_generation_prompt=True)
             if chat_template and getattr(tok, "chat_template", None) else p for p in prompts]
    feats = []
    with torch.no_grad():
        for i in range(0, len(texts), batch_size):
            enc = tok(texts[i:i + batch_size], return_tensors="pt", padding=True, truncation=True, max_length=max_len).to(dev)
            hs = model(**enc).hidden_states[layer]
            last = hs[:, -1, :].float()
            m = enc["attention_mask"].unsqueeze(-1).to(hs.dtype)
            mean = ((hs * m).sum(1) / m.sum(1)).float()
            feats.append(torch.cat([last, mean], dim=-1).cpu().numpy())
    arr = np.vstack(feats)
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.save(cache, arr)
    return arr


def fit_probe(X_train: np.ndarray, y_train: np.ndarray, X_test: np.ndarray, kind: str = "regression", seed: int = 0) -> np.ndarray:
    """Ridge (regression) or L2 logistic (binary) probe; regularisation chosen by internal CV on TRAIN only."""
    if kind == "regression":
        model = make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-1, 5, 14)))
        model.fit(X_train, y_train)
        return np.clip(model.predict(X_test), np.min(y_train), np.max(y_train))
    model = make_pipeline(StandardScaler(), LogisticRegressionCV(Cs=8, cv=5, max_iter=2000, random_state=seed, scoring="neg_log_loss"))
    model.fit(X_train, y_train)
    return model.predict_proba(X_test)[:, 1]

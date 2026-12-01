"""Unified, seeded training/prediction for the text models.

    M2  prompt-only encoder, task loss only                      (mode=prompt, kd_lambda=0)
    M3  code-only encoder                                        (mode=code)
    M4  joint prompt+code teacher                                (mode=joint)
    M5  prompt-only student distilled from M4 OUT-OF-FOLD preds  (mode=prompt, kd_lambda>0)
    M7  M5 trained with the multi-task config (pass-rate Binomial + heteroscedastic quality/security heads);
        any further architectural change must be pre-registered before it is run on the test split

M2 and M5 share architecture, optimiser, schedule, epochs, seed and data; they differ ONLY in the distillation term.
That is what makes "does distillation help?" a controlled comparison (the original never trained M2).

NOT executed in the authoring sandbox (no torch / GPU / hub access). Run ``tests/test_heads.py`` and the 
smoke command in docs/RUNBOOK.md on your machine first.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import yaml
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModel, AutoTokenizer, get_linear_schedule_with_warmup

from codelens.models.heads import MultiTaskHead, distill_loss, task_loss


def set_determinism(seed: int) -> None:
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = True, False


# ----------------------------------------------------------------------------- data ---------
class RecordDataset(Dataset):
    def __init__(self, df: pd.DataFrame, targets: dict, teacher: Optional[pd.DataFrame] = None):
        self.df, self.targets = df.reset_index(drop=True), targets
        self.teacher = None if teacher is None else teacher.set_index("record_id")

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        r = self.df.iloc[i]
        item = {"prompt": str(r["prompt"]), "code": str(r["code"]), "record_id": r["record_id"], "y": {}, "teacher": {}}
        for name, spec in self.targets.items():
            if spec["kind"] == "gaussian":
                v = r.get(spec["col"], float("nan"))
                item["y"][name] = (float(v), 1.0 if not (v is None or math.isnan(float(v))) else 0.0)
            else:
                k, n = r.get(spec["k_col"], float("nan")), r.get(spec["n_col"], float("nan"))
                ok = not (math.isnan(float(k)) or math.isnan(float(n)) or float(n) <= 0)
                item["y"][name] = (float(k) if ok else 0.0, float(n) if ok else 1.0, 1.0 if ok else 0.0)
            if self.teacher is not None and r["record_id"] in self.teacher.index:
                tr = self.teacher.loc[r["record_id"]]
                col = f"{name}_mu" if spec["kind"] == "gaussian" else f"{name}_prob"
                if col in tr and not pd.isna(tr[col]):
                    item["teacher"][name] = float(tr[col])
        return item


def make_collate(tok_prompt, tok_code, mode: str, targets: dict, max_len: int):
    def collate(items):
        b = {"record_id": [x["record_id"] for x in items], "y": {}, "teacher": {}}
        if mode in ("prompt", "joint"):
            b["prompt"] = tok_prompt([x["prompt"] for x in items], truncation=True, padding=True, max_length=max_len, return_tensors="pt")
        if mode in ("code", "joint"):
            b["code"] = tok_code([x["code"] for x in items], truncation=True, padding=True, max_length=max_len, return_tensors="pt")
        for name, spec in targets.items():
            vals = [x["y"][name] for x in items]
            if spec["kind"] == "gaussian":
                y, m = zip(*vals)
                b["y"][name] = {"y": torch.tensor([0.0 if mm == 0 else v for v, mm in zip(y, m)]), "mask": torch.tensor(m)}
            else:
                k, n, m = zip(*vals)
                b["y"][name] = {"k": torch.tensor(k), "n": torch.tensor(n), "mask": torch.tensor(m)}
            tv = [x["teacher"].get(name) for x in items]
            if any(v is not None for v in tv):
                key = "mu" if spec["kind"] == "gaussian" else "prob"
                b["teacher"][name] = {key: torch.tensor([0.0 if v is None else v for v in tv]),
                                      "mask": torch.tensor([0.0 if v is None else 1.0 for v in tv])}
        return b
    return collate


# ----------------------------------------------------------------------------- model --------
def mean_pool(last_hidden, mask):
    m = mask.unsqueeze(-1).to(last_hidden.dtype)
    return (last_hidden * m).sum(1) / m.sum(1).clamp_min(1.0)


class TextModel(nn.Module):
    def __init__(self, mode: str, prompt_enc: str, code_enc: str, kinds: dict, hidden: int = 256):
        super().__init__()
        self.mode = mode
        self.penc = AutoModel.from_pretrained(prompt_enc) if mode in ("prompt", "joint") else None
        self.cenc = AutoModel.from_pretrained(code_enc) if mode in ("code", "joint") else None
        dim = sum(e.config.hidden_size for e in (self.penc, self.cenc) if e is not None)
        self.head = MultiTaskHead(dim, kinds, hidden)

    def forward(self, batch):
        feats = []
        if self.penc is not None:
            p = batch["prompt"]
            feats.append(mean_pool(self.penc(**p).last_hidden_state, p["attention_mask"]))
        if self.cenc is not None:
            c = batch["code"]
            feats.append(mean_pool(self.cenc(**c).last_hidden_state, c["attention_mask"]))
        return self.head(torch.cat(feats, dim=-1))


def to_device(b, dev):
    out = {}
    for k, v in b.items():
        if k == "record_id":
            out[k] = v
        elif isinstance(v, dict):
            out[k] = to_device(v, dev)
        elif hasattr(v, "to"):
            out[k] = v.to(dev)
        else:
            out[k] = v
    return out


# ----------------------------------------------------------------------------- fit -----------
def fit_and_predict(cfg: dict, mode: str, train_df: pd.DataFrame, eval_dfs: dict[str, pd.DataFrame], seed: int,
                    teacher_oof: Optional[pd.DataFrame] = None, kd_lambda: float = 0.0, log=print) -> dict[str, pd.DataFrame]:
    set_determinism(seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    targets = cfg["targets"]
    kinds = {n: s["kind"] for n, s in targets.items()}
    tp, tc = cfg["models"]["prompt_encoder"], cfg["models"]["code_encoder"]
    tok_p, tok_c = AutoTokenizer.from_pretrained(tp), AutoTokenizer.from_pretrained(tc)
    collate = make_collate(tok_p, tok_c, mode, targets, cfg["train"]["max_len"])
    g = torch.Generator().manual_seed(seed)

    # standardise gaussian targets using TRAIN statistics only
    stats = {}
    train_df = train_df.copy()
    eval_dfs = {k: v.copy() for k, v in eval_dfs.items()}
    for n, s in targets.items():
        if s["kind"] == "gaussian":
            mu, sd = float(train_df[s["col"]].mean()), float(train_df[s["col"]].std() or 1.0)
            stats[n] = (mu, sd)
            for df in [train_df, *eval_dfs.values()]:
                df[s["col"]] = (df[s["col"]] - mu) / sd
    teacher_std = None
    if teacher_oof is not None:
        teacher_std = teacher_oof.copy()
        for n, (mu, sd) in stats.items():
            if f"{n}_mu" in teacher_std:
                teacher_std[f"{n}_mu"] = (teacher_std[f"{n}_mu"] - mu) / sd

    # inner validation split by GROUP for early stopping (never touches the test split)
    groups = train_df["group"].unique()
    rng = np.random.RandomState(seed)
    val_groups = set(rng.choice(groups, size=max(1, int(0.1 * len(groups))), replace=False))
    inner_val = train_df[train_df["group"].isin(val_groups)]
    inner_train = train_df[~train_df["group"].isin(val_groups)]

    model = TextModel(mode, tp, tc, kinds, cfg["train"].get("head_hidden", 256)).to(dev)
    tr = DataLoader(RecordDataset(inner_train, targets, teacher_std), batch_size=cfg["train"]["batch_size"], shuffle=True,
                    collate_fn=collate, generator=g)
    steps = len(tr) * cfg["train"]["epochs"]
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["train"]["lr"], weight_decay=cfg["train"].get("weight_decay", 0.01))
    sched = get_linear_schedule_with_warmup(opt, int(0.1 * steps), steps)
    best, best_state, bad = float("inf"), None, 0

    def evaluate(df):
        model.eval(); tot, n = 0.0, 0
        with torch.no_grad():
            for b in DataLoader(RecordDataset(df, targets), batch_size=cfg["train"]["batch_size"], collate_fn=collate):
                b = to_device(b, dev)
                loss, _ = task_loss(model(b), b["y"], kinds, cfg["train"].get("task_weights"))
                tot += float(loss) * len(b["record_id"]); n += len(b["record_id"])
        return tot / max(n, 1)

    for epoch in range(cfg["train"]["epochs"]):
        model.train(); t0 = time.time()
        for b in tr:
            b = to_device(b, dev)
            preds = model(b)
            loss, _ = task_loss(preds, b["y"], kinds, cfg["train"].get("task_weights"))
            if kd_lambda > 0 and b["teacher"]:
                loss = (1 - kd_lambda) * loss + kd_lambda * distill_loss(preds, b["teacher"], kinds)
            opt.zero_grad(); loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step()
        v = evaluate(inner_val)
        log(f"[{mode} seed={seed}] epoch {epoch + 1} val_loss={v:.4f} ({time.time() - t0:.0f}s)")
        if v < best - 1e-4:
            best, bad = v, 0
            best_state = {k: x.detach().cpu().clone() for k, x in model.state_dict().items()}
        else:
            bad += 1
            if bad >= cfg["train"].get("patience", 2):
                break
    if best_state is not None:
        model.load_state_dict(best_state)

    out = {}
    model.eval()
    for name, df in eval_dfs.items():
        rows = []
        with torch.no_grad():
            for b in DataLoader(RecordDataset(df, targets), batch_size=cfg["train"]["batch_size"], collate_fn=collate):
                b = to_device(b, dev)
                p = model(b)
                for i, rid in enumerate(b["record_id"]):
                    row = {"record_id": rid, "model": mode, "seed": seed}
                    for tname, (a, lv) in p.items():
                        if kinds[tname] == "gaussian":
                            mu, sd = stats[tname]
                            row[f"{tname}_mu"] = float(a[i]) * sd + mu
                            row[f"{tname}_sigma"] = float(torch.exp(0.5 * lv[i])) * sd
                        else:
                            row[f"{tname}_prob"] = float(torch.sigmoid(a[i]))
                    rows.append(row)
        out[name] = pd.DataFrame(rows)
    return out


def make_oof_teacher(cfg, train_df, seed, k=5, log=print) -> pd.DataFrame:
    """Out-of-fold M4 predictions for every TRAIN row (each row predicted by a teacher that never saw its group)."""
    from sklearn.model_selection import GroupKFold
    parts = []
    for f, (tri, tei) in enumerate(GroupKFold(n_splits=k).split(train_df, groups=train_df["group"])):
        log(f"[oof-teacher seed={seed}] fold {f + 1}/{k}")
        parts.append(fit_and_predict(cfg, "joint", train_df.iloc[tri], {"oof": train_df.iloc[tei]}, seed, log=log)["oof"])
    return pd.concat(parts, ignore_index=True)


MODEL_SPECS = {  # model id -> (mode, uses_kd)
    "M2": ("prompt", False), "M3": ("code", False), "M4": ("joint", False), "M5": ("prompt", True), "M7": ("prompt", True),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--data", required=True, help="CSV with record_id,prompt,code,group,split + target columns")
    ap.add_argument("--model", choices=sorted(MODEL_SPECS), required=True)
    ap.add_argument("--seeds", type=int, nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--eval-splits", nargs="+", default=["val", "test"])
    a = ap.parse_args()
    cfg = yaml.safe_load(Path(a.config).read_text())
    df = pd.read_csv(a.data)
    train = df[df["split"] == "train"]
    evals = {s: df[df["split"] == s] for s in a.eval_splits}
    mode, uses_kd = MODEL_SPECS[a.model]
    out_dir = Path(a.out); out_dir.mkdir(parents=True, exist_ok=True)
    for seed in a.seeds:
        oof = None
        if uses_kd:
            oof_path = out_dir / f"teacher_oof_seed{seed}.csv"
            if oof_path.exists():
                oof = pd.read_csv(oof_path)
            else:
                oof = make_oof_teacher(cfg, train, seed, cfg["train"].get("oof_folds", 5)); oof.to_csv(oof_path, index=False)
        res = fit_and_predict(cfg, mode, train, evals, seed, teacher_oof=oof, kd_lambda=cfg["train"]["kd_lambda"] if uses_kd else 0.0)
        for split, pred in res.items():
            pred["model_id"] = a.model
            pred.to_csv(out_dir / f"{a.model}_{split}_seed{seed}.csv", index=False)
    (out_dir / f"{a.model}_run.json").write_text(json.dumps({"config": cfg, "seeds": a.seeds, "model": a.model}, indent=2))


if __name__ == "__main__":
    main()

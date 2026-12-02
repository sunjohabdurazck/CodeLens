"""Leakage-safe, deterministic, auditable dataset splitting.

Original ``split_dataset.py`` split by ``conversation_id`` only. That leaves leakage through:
* the same / near-identical prompt appearing in different conversations (copy-pasted tasks),
* the same / near-identical code under different prompts,
* the same user (``hashed_ip`` in WildChat) in train and test.

Here every record is connected to every other record that shares ANY of: conversation id, user hash,
prompt near-duplicate cluster, or code near-duplicate cluster. The connected components ("groups")
are the atomic unit of splitting, so a group can never straddle train/val/test.

Determinism: groups are ordered by a hash of their smallest member ``record_id`` salted with the seed
(independent of input row order), then assigned greedily to whichever split is furthest below its target
size. The manifest records seed, config, input hash and a SHA-256 per split so a reviewer can verify the
split byte-for-byte.
"""
from __future__ import annotations

import hashlib
import json
import platform
from collections import defaultdict
from datetime import datetime, timezone
from typing import Optional, Sequence

from .dedup import UnionFind, cluster_near_duplicates, normalise_code, normalise_text


def record_id(prompt: str, code: str, conversation_id: str = "", turn_index: int = 0) -> str:
    h = hashlib.sha256(f"{conversation_id}\x1f{turn_index}\x1f{prompt}\x1f{code}".encode("utf-8")).hexdigest()
    return h[:16]


def build_groups(
    records: Sequence[dict],
    prompt_threshold: float = 0.8,
    code_threshold: float = 0.8,
    seed: int = 13,
) -> list[int]:
    """Connected-component group id per record. Needs keys: prompt, code, conversation_id; optional user_hash."""
    n = len(records)
    uf = UnionFind(n)

    def link_by_key(keys: Sequence[Optional[str]]):
        first: dict[str, int] = {}
        for i, k in enumerate(keys):
            if not k:
                continue
            if k in first:
                uf.union(first[k], i)
            else:
                first[k] = i

    link_by_key([r.get("conversation_id") for r in records])
    link_by_key([r.get("user_hash") for r in records])

    for texts, thr, norm in (
        ([r["prompt"] for r in records], prompt_threshold, normalise_text),
        ([r["code"] for r in records], code_threshold, normalise_code),
    ):
        clusters = cluster_near_duplicates(texts, threshold=thr, seed=seed, normaliser=norm)
        first: dict[int, int] = {}
        for i, c in enumerate(clusters):
            if c in first:
                uf.union(first[c], i)
            else:
                first[c] = i
    return [uf.find(i) for i in range(n)]


def assign_splits(
    groups: Sequence[int],
    ids: Sequence[str],
    fractions: dict[str, float],
    seed: int,
) -> list[str]:
    assert abs(sum(fractions.values()) - 1.0) < 1e-9, "fractions must sum to 1"
    members: dict[int, list[int]] = defaultdict(list)
    for i, g in enumerate(groups):
        members[g].append(i)

    def order_key(g: int) -> str:
        anchor = min(ids[i] for i in members[g])
        return hashlib.sha256(f"{seed}:{anchor}".encode()).hexdigest()

    ordered = sorted(members, key=order_key)
    total = len(groups)
    target = {s: f * total for s, f in fractions.items()}
    filled = {s: 0 for s in fractions}
    out = [""] * total
    for g in ordered:
        size = len(members[g])
        # split whose fill ratio is lowest after considering the group; ties broken by name for determinism
        s = min(fractions, key=lambda k: ((filled[k] + size) / max(target[k], 1e-9), k))
        for i in members[g]:
            out[i] = s
        filled[s] += size
    return out


def make_manifest(records, ids, splits, groups, config: dict, input_sha256: str) -> dict:
    per_split: dict[str, list[str]] = defaultdict(list)
    for rid, s in zip(ids, splits):
        per_split[s].append(rid)
    group_sizes = defaultdict(int)
    for g in groups:
        group_sizes[g] += 1
    try:
        import numpy, sklearn  # noqa
        versions = {"numpy": numpy.__version__, "sklearn": sklearn.__version__}
    except Exception:  # pragma: no cover
        versions = {}
    return {
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "python": platform.python_version(),
        "libs": versions,
        "config": config,
        "input_sha256": input_sha256,
        "n_records": len(ids),
        "n_groups": len(group_sizes),
        "largest_group": max(group_sizes.values()) if group_sizes else 0,
        "splits": {
            s: {"n": len(v), "sha256": hashlib.sha256("\n".join(sorted(v)).encode()).hexdigest()}
            for s, v in sorted(per_split.items())
        },
    }


def verify_no_leakage(records: Sequence[dict], splits: Sequence[str], groups: Sequence[int]) -> None:
    """Raise AssertionError if any group, conversation, or user spans >1 split."""
    for name, keyfn in (
        ("group", lambda i: groups[i]),
        ("conversation_id", lambda i: records[i].get("conversation_id")),
        ("user_hash", lambda i: records[i].get("user_hash")),
    ):
        seen: dict = {}
        for i in range(len(records)):
            k = keyfn(i)
            if k in (None, ""):
                continue
            if k in seen and seen[k] != splits[i]:
                raise AssertionError(f"leak: {name}={k!r} appears in {seen[k]} and {splits[i]}")
            seen[k] = splits[i]


def split_records(records: Sequence[dict], fractions: dict[str, float], seed: int = 13,
                  prompt_threshold: float = 0.8, code_threshold: float = 0.8):
    ids = [record_id(r["prompt"], r["code"], r.get("conversation_id", ""), r.get("turn_index", 0)) for r in records]
    groups = build_groups(records, prompt_threshold, code_threshold, seed)
    splits = assign_splits(groups, ids, fractions, seed)
    verify_no_leakage(records, splits, groups)
    cfg = {"seed": seed, "fractions": fractions, "prompt_threshold": prompt_threshold, "code_threshold": code_threshold}
    input_sha = hashlib.sha256(json.dumps(sorted(ids)).encode()).hexdigest()
    return ids, groups, splits, make_manifest(records, ids, splits, groups, cfg, input_sha)


def repeated_group_kfold(groups: Sequence[int], k: int = 5, repeats: int = 3, seed: int = 13):
    """Yield (repeat, fold, train_idx, test_idx). Use when n is too small for a single trustworthy test set
    (the original had 12 test rows). Report mean +- CI over repeats x folds, never a single split."""
    uniq = sorted(set(groups))
    for r in range(repeats):
        order = sorted(uniq, key=lambda g: hashlib.sha256(f"{seed}:{r}:{g}".encode()).hexdigest())
        fold_of = {g: i % k for i, g in enumerate(order)}
        for f in range(k):
            test = [i for i, g in enumerate(groups) if fold_of[g] == f]
            train = [i for i, g in enumerate(groups) if fold_of[g] != f]
            yield r, f, train, test

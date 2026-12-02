"""Exact + near-duplicate detection at prompt, code and pair level.

The original ``deduplicate.py`` (a) compared **code only** and (b) *dropped* near-duplicates after
the fact, never *clustering* them. Dropping is not enough for leakage control: a paraphrased prompt
with a different code body, or the same code under two different prompts, would still sit in
different splits. Here duplicates are clustered; the clusters feed ``split.py`` so every member of a
cluster lands in the same split.

Method: normalise -> character k-shingles -> MinHash (``num_perm`` permutations, deterministic seed)
-> banded LSH candidate generation -> exact Jaccard verification -> union-find.
"""
from __future__ import annotations

import hashlib
import re
from collections import defaultdict
from typing import Callable, Hashable, Iterable, Sequence

import numpy as np

_PRIME = (1 << 31) - 1  # 2^31-1; a*x+b stays < 2^63 so uint64 vectorised math is exact


class UnionFind:
    def __init__(self, n: int):
        self.p = list(range(n))

    def find(self, x: int) -> int:
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]
            x = self.p[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.p[max(ra, rb)] = min(ra, rb)  # smallest index is the root -> deterministic


def normalise_code(code: str) -> str:
    """Strip comments/blank lines and collapse whitespace; keep identifiers (rename-robustness is
    handled separately by ``normalise_identifiers``)."""
    code = re.sub(r"(?m)^\s*(#|//).*$", "", code)
    code = re.sub(r"/\*.*?\*/", "", code, flags=re.S)
    return re.sub(r"\s+", " ", code).strip().lower()


def normalise_identifiers(code: str) -> str:
    """Replace identifiers with a placeholder so renamed-variable clones collide. Keywords are kept."""
    code = normalise_code(code)
    kw = {"def", "class", "return", "if", "else", "elif", "for", "while", "import", "from", "in", "not", "and",
          "or", "function", "const", "let", "var", "public", "private", "static", "void", "int", "string", "try",
          "except", "catch", "finally", "new", "this", "self", "true", "false", "none", "null", "print"}
    return re.sub(r"[a-z_][a-z0-9_]*", lambda m: m.group(0) if m.group(0) in kw else "id", code)


def normalise_text(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s]", " ", text.lower())).strip()


def exact_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def shingles(text: str, k: int = 5) -> frozenset[int]:
    if len(text) <= k:
        return frozenset({int.from_bytes(hashlib.blake2b(text.encode(), digest_size=8).digest(), "big")})
    return frozenset(
        int.from_bytes(hashlib.blake2b(text[i:i + k].encode(), digest_size=8).digest(), "big")
        for i in range(len(text) - k + 1)
    )


def jaccard(a: frozenset, b: frozenset) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def _minhash(sh: frozenset[int], a: np.ndarray, b: np.ndarray) -> np.ndarray:
    x = np.fromiter((v % _PRIME for v in sh), dtype=np.uint64, count=len(sh))
    return ((a[:, None] * x[None, :] + b[:, None]) % np.uint64(_PRIME)).min(axis=1)


def cluster_near_duplicates(
    texts: Sequence[str],
    threshold: float = 0.8,
    k: int = 5,
    num_perm: int = 64,
    bands: int = 16,
    seed: int = 13,
    normaliser: Callable[[str], str] = normalise_text,
) -> list[int]:
    """Return a cluster id per input (the smallest member index of its cluster).

    Exact duplicates are merged first (cheap), then LSH candidates are verified with true Jaccard.
    """
    n = len(texts)
    norm = [normaliser(t) for t in texts]
    uf = UnionFind(n)

    first_seen: dict[str, int] = {}
    for i, t in enumerate(norm):
        h = exact_hash(t)
        if h in first_seen:
            uf.union(first_seen[h], i)
        else:
            first_seen[h] = i

    reps = sorted({uf.find(i) for i in range(n)})
    sh = {i: shingles(norm[i], k) for i in reps}
    rng = np.random.RandomState(seed)
    a = rng.randint(1, _PRIME - 1, size=num_perm).astype(np.uint64)
    b = rng.randint(0, _PRIME - 1, size=num_perm).astype(np.uint64)
    rows = num_perm // bands

    buckets: dict[tuple, list[int]] = defaultdict(list)
    for i in reps:
        sig = _minhash(sh[i], a, b)
        for band in range(bands):
            key = (band, tuple(int(v) for v in sig[band * rows:(band + 1) * rows]))
            buckets[key].append(i)

    checked: set[tuple[int, int]] = set()
    for members in buckets.values():
        for ii in range(len(members)):
            for jj in range(ii + 1, len(members)):
                pair = (members[ii], members[jj])
                if pair in checked:
                    continue
                checked.add(pair)
                if jaccard(sh[pair[0]], sh[pair[1]]) >= threshold:
                    uf.union(*pair)
    return [uf.find(i) for i in range(n)]


def exact_duplicate_report(texts: Iterable[str]) -> dict:
    hs = [exact_hash(normalise_text(t)) for t in texts]
    uniq = len(set(hs))
    return {"n": len(hs), "unique": uniq, "duplicate_rate": 0.0 if not hs else 1 - uniq / len(hs)}


def cross_split_leaks(texts_a: Sequence[str], texts_b: Sequence[str], threshold: float = 0.8,
                      normaliser: Callable[[str], str] = normalise_text) -> list[tuple[int, int, float]]:
    """Brute-force audit: near-duplicate pairs (i in A, j in B). Used by the leakage test, not by
    the pipeline (the pipeline prevents leakage by construction)."""
    sa = [shingles(normaliser(t)) for t in texts_a]
    sb = [shingles(normaliser(t)) for t in texts_b]
    leaks = []
    for i, x in enumerate(sa):
        for j, y in enumerate(sb):
            s = jaccard(x, y)
            if s >= threshold:
                leaks.append((i, j, round(s, 3)))
    return leaks

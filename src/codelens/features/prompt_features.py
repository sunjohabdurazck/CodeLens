"""Prompt-side features (prompt text ONLY - nothing derived from the generated code, so no target leakage).

Changes vs the original: avoids the 'unbounded numeric feature' problem (log-scaled lengths), counts
requirement-style signals separately, and returns a fixed-order vector so M1 is reproducible.
"""
from __future__ import annotations

import math
import re

import numpy as np

_SPEC = re.compile(r"\b(must|should|shall|return(s)?|input|output|parameter|argument|constraint|edge case|"
                   r"example|e\.g\.|for instance|raise|exception|time complexity|O\(|unit test|type hint)\b", re.IGNORECASE)
_VAGUE = re.compile(r"\b(something|somehow|maybe|kind of|sort of|etc\.?|whatever|stuff|thing|some)\b", re.IGNORECASE)
_LANG = re.compile(r"\b(python|javascript|typescript|java|c\+\+|c#|go|rust|php|ruby|kotlin|swift|sql|bash)\b", re.IGNORECASE)

FEATURE_NAMES = [
    "log_chars", "log_words", "n_sentences", "avg_word_len", "has_code_block", "n_spec_markers", "n_vague_markers",
    "n_question_marks", "mentions_language", "n_bullets", "n_digits_ratio", "has_example_io", "n_constraints_words",
]


def prompt_feature_vector(prompt: str) -> np.ndarray:
    words = prompt.split()
    sents = [s for s in re.split(r"[.!?\n]+", prompt) if s.strip()]
    return np.array([
        math.log1p(len(prompt)), math.log1p(len(words)), len(sents),
        sum(map(len, words)) / len(words) if words else 0.0,
        float("```" in prompt), len(_SPEC.findall(prompt)), len(_VAGUE.findall(prompt)),
        prompt.count("?"), float(bool(_LANG.search(prompt))),
        len(re.findall(r"(?m)^\s*([-*]|\d+[.)])\s+", prompt)),
        sum(c.isdigit() for c in prompt) / max(len(prompt), 1),
        float(bool(re.search(r"(?i)\b(example|input:|output:|e\.g\.)", prompt))),
        len(re.findall(r"(?i)\b(must|should|only|without|at most|at least|no more than)\b", prompt)),
    ], dtype=float)

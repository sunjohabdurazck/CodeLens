"""Prompt/code pair extraction (replaces ``src/mining/filter_pairs.py``).

Bugs fixed relative to the original:

1. The fence regex ``r"```(\\w*)\\n(.*?)```"`` could not match info strings such as
   ``c++`` / ``c#`` / ``objective-c``; it then paired the *closing* fence of one block with the
   *opening* fence of the next and returned prose as "code". Reproduced: for
   "```c++ ... ``` and ```python ... ```" the old code returned ``[("unknown", "and")]``.
2. ``CODE_REQUEST_RE`` matched the bare words "code", "class", "function", "program", so most
   questions *about* code passed Pass 1. We keep a recall-oriented filter but tag the reason and
   leave precision to the classifier + manual audit.
3. Language was "unknown" for ~1/3 of pairs because untagged fences were not identified.
4. Several code blocks from one answer each became a separate "independent" sample with the same
   prompt. We emit ONE record per (conversation, turn) with the largest block as the primary
   code and ``n_code_blocks`` as metadata, so prompts are not silently duplicated.
5. Multi-turn context ("fix it", "the code above") produced prompts that cannot be understood
   without earlier turns. These are flagged ``context_dependent`` and excluded from the main set.
"""
from __future__ import annotations

import ast
import re
from dataclasses import dataclass, field
from typing import Iterator, Optional

FENCE_RE = re.compile(
    r"^[ \t]{0,3}(?P<fence>`{3,}|~{3,})[ \t]*(?P<info>[^\n`]*)\n(?P<body>.*?)^[ \t]{0,3}(?P=fence)[ \t]*$",
    re.DOTALL | re.MULTILINE,
)

LANG_ALIASES = {
    "py": "python", "python3": "python", "py3": "python", "ipython": "python",
    "js": "javascript", "node": "javascript", "nodejs": "javascript", "jsx": "javascript",
    "ts": "typescript", "tsx": "typescript",
    "c++": "cpp", "cxx": "cpp", "cc": "cpp", "c#": "csharp", "cs": "csharp",
    "sh": "bash", "shell": "bash", "zsh": "bash", "console": "bash",
    "golang": "go", "rb": "ruby", "kt": "kotlin", "rs": "rust", "yml": "yaml",
    "ps1": "powershell", "html5": "html", "objective-c": "objc",
}
_SIGNATURES = {
    "javascript": [r"\bconst\s+\w+\s*=", r"=>", r"\bconsole\.log\b", r"\brequire\(", r"\bdocument\.\w+"],
    "typescript": [r":\s*(string|number|boolean)\b", r"\binterface\s+\w+", r"\bimport\s+.*\s+from\s+['\"]"],
    "java": [r"\bpublic\s+(static\s+)?(class|void)\b", r"System\.out\.print", r"\bimport\s+java\."],
    "cpp": [r"#include\s*<", r"\bstd::", r"\bcout\s*<<", r"\bint\s+main\s*\("],
    "csharp": [r"\busing\s+System", r"\bnamespace\s+\w+", r"Console\.Write"],
    "php": [r"<\?php", r"\$\w+\s*="],
    "bash": [r"^#!/bin/(ba)?sh", r"\becho\s+", r"\bfi\b$", r"\bdone\b$"],
    "sql": [r"(?i)\bselect\b.+\bfrom\b", r"(?i)\binsert\s+into\b", r"(?i)\bcreate\s+table\b"],
    "html": [r"<!DOCTYPE html", r"<html", r"<div\b"],
    "go": [r"\bfunc\s+\w+\(", r"\bpackage\s+main\b", r"fmt\.Print"],
    "rust": [r"\bfn\s+\w+\(", r"\blet\s+mut\b", r"println!\("],
    "lua": [r"\bfunction\s+\w+\(.*\)\s*$", r"\bend\b$", r"\blocal\s+\w+"],
}


def normalize_lang(info: str) -> str:
    tok = (info or "").strip().split()[0].lower().strip("{}.") if (info or "").strip() else ""
    return LANG_ALIASES.get(tok, tok) or "unknown"


def detect_language(code: str, hint: str = "unknown") -> tuple[str, str]:
    """Return ``(language, source)`` where source is ``fence`` | ``heuristic`` | ``unknown``.

    The heuristic is deliberately conservative; every heuristic label must be audited on a random
    sample (record the confusion matrix in the dataset card) before it is trusted.
    """
    hint = normalize_lang(hint)
    if hint != "unknown":
        return hint, "fence"
    try:
        tree = ast.parse(code)
        if any(isinstance(n, (ast.FunctionDef, ast.ClassDef, ast.Import, ast.ImportFrom)) for n in ast.walk(tree)):
            return "python", "heuristic"
    except (SyntaxError, ValueError):
        pass
    scores = {lang: sum(bool(re.search(p, code, re.M)) for p in pats) for lang, pats in _SIGNATURES.items()}
    best, score = max(scores.items(), key=lambda kv: kv[1])
    runner_up = sorted(scores.values())[-2]
    if score >= 2 and score > runner_up:
        return best, "heuristic"
    return "unknown", "unknown"


# --- task type: transparent rule-based baseline ------------------------------------------
_TASK_RULES = [
    ("refactoring", r"\b(refactor|clean up|simplify|optimi[sz]e|improve (this|the) code|rewrite)\b"),
    ("debugging", r"\b(fix|debug|bug|error|exception|traceback|doesn'?t work|not working|fails?)\b"),
    ("testing", r"\b(unit test|test case|pytest|unittest|jest|mock)\b"),
    ("api_integration", r"\b(api|endpoint|rest|http|request|webhook|oauth|sdk|firebase|stripe|aws|database|sql|orm)\b"),
    ("algorithm", r"\b(algorithm|sort|search|dynamic programming|recursion|graph|tree|complexity|prime|fibonacci|palindrome)\b"),
    ("function_generation", r"\b(write|create|implement|make|generate|build)\b.*\b(function|method|class|script|program)\b"),
]


def classify_task(prompt: str) -> str:
    """First-match rule classifier. It is a *baseline*; validate against >=200 hand labels
    (report accuracy and macro-F1 in the dataset card) before using it for per-task breakdowns."""
    p = prompt.lower()
    for label, pat in _TASK_RULES:
        if re.search(pat, p):
            return label
    return "other"


_CONTEXT_RE = re.compile(
    r"(?i)\b(the (above|previous|earlier) (code|function|script|answer)|as (you|we) (said|discussed)|"
    r"continue|same (code|thing) (as|but)|your (last|previous) (answer|code|response)|try again|"
    r"that (code|function|script|doesn'?t|did not))\b"
)
_CODE_REQUEST_RE = re.compile(
    r"(?i)\b(write|implement|create|generate|build|make|fix|debug|refactor|convert|translate|complete|"
    r"add|modify|update|optimi[sz]e|code (for|to)|script (for|to)|function (for|to|that))\b"
)


@dataclass
class Pair:
    conversation_id: str
    turn_index: int
    prompt: str
    code: str
    language: str
    language_source: str
    task_type: str
    n_code_blocks: int
    context_dependent: bool
    generator_model: Optional[str] = None
    user_hash: Optional[str] = None
    extra: dict = field(default_factory=dict)


def extract_code_blocks(text: str) -> Iterator[tuple[str, str]]:
    for m in FENCE_RE.finditer(text):
        body = m.group("body").strip("\n")
        if body.strip():
            yield normalize_lang(m.group("info")), body


def iter_pairs(conversations: Iterator[dict], min_code_chars: int = 30) -> Iterator[Pair]:
    """``conversations``: dicts with ``id``, ``turns=[{role,text}]`` and optional ``model``, ``user_hash``."""
    for conv in conversations:
        turns = conv.get("turns", [])
        for i in range(len(turns) - 1):
            u, a = turns[i], turns[i + 1]
            if u.get("role") != "user" or a.get("role") != "assistant":
                continue
            utext, atext = (u.get("text") or "").strip(), (a.get("text") or "")
            if not utext or not atext or not _CODE_REQUEST_RE.search(utext):
                continue
            blocks = list(extract_code_blocks(atext))
            blocks = [(lang, code) for lang, code in blocks if len(code) >= min_code_chars]
            if not blocks:
                continue
            hint, code = max(blocks, key=lambda b: len(b[1]))  # primary = largest block
            lang, src = detect_language(code, hint)
            yield Pair(
                conversation_id=str(conv.get("id", "unknown")),
                turn_index=i,
                prompt=utext,
                code=code,
                language=lang,
                language_source=src,
                task_type=classify_task(utext),
                n_code_blocks=len(blocks),
                context_dependent=(i > 0) and bool(_CONTEXT_RE.search(utext)) or (i > 0 and len(utext) < 40),
                generator_model=conv.get("model"),
                user_hash=conv.get("user_hash"),
            )

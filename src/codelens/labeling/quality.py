"""Multi-dimensional, failure-aware code measurement (replaces ``acqp.py`` / ``static_analysis.py``).

Problems with the original ACQP (verified by running the code, see docs/AUDIT.md):

* If ``pylint`` was missing from PATH / timed out / emitted non-JSON, ``features.get("pylint_score") or 0.0``
  silently turned the failure into **ACQP = 0.0**. A good snippet scored 0.0 when the tools were absent
  (reproduced). The reported 39/92 zero labels are therefore *uninterpretable* until re-labelled with
  tool-failure tracking: "terrible code" and "tool failed" were indistinguishable.
* Weights (0.5 per bandit finding irrespective of severity, 0.1 per complexity point, cap 20) were
  arbitrary; ``config.py`` declared severity weights that ``acqp.py`` never used.
* Execution results were collected but not part of the score, contradicting the README.
* A "stub" returning ``True`` for ``is_prime`` scored 8.9/10, and ``subprocess.call(shell=True)`` scored
  8.9/10, so ACQP measures lint-cleanliness, not correctness or safety.

Design here: report **dimensions separately**; every value is ``None`` (NaN) when its tool failed, with a
``tool_status`` map; **no composite** is produced. A composite may only be derived later with
``fit_composite`` against human ratings (see evaluation/human_validation.py).
"""
from __future__ import annotations

import ast
import json
import subprocess
import sys
import tempfile
from collections import Counter
from pathlib import Path
from typing import Optional

TOOL_TIMEOUT_S = 60
# Environment-dependent messages: whether a package is installed on the labelling machine says nothing
# about the generated code. They are excluded from lint counts.
PYLINT_DISABLE = "import-error,no-name-in-module,no-member,unused-import,wrong-import-position,missing-final-newline"


def _run_module(module: str, args: list[str], path: Path) -> tuple[Optional[str], str]:
    try:
        res = subprocess.run([sys.executable, "-m", module, *args, str(path)], capture_output=True, text=True,
                             encoding="utf-8", errors="replace", timeout=TOOL_TIMEOUT_S)
        return res.stdout, "ok"
    except subprocess.TimeoutExpired:
        return None, "failed:timeout"
    except Exception as e:  # noqa: BLE001
        return None, f"failed:{type(e).__name__}"


def structural_metrics(code: str) -> dict:
    """AST-based structure/readability measures. Python only."""
    tree = ast.parse(code)
    funcs = [n for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))]
    classes = [n for n in ast.walk(tree) if isinstance(n, ast.ClassDef)]
    lines = [l for l in code.splitlines()]
    loc = sum(1 for l in lines if l.strip() and not l.strip().startswith("#"))
    comments = sum(1 for l in lines if l.strip().startswith("#"))

    def depth(node, d=0):
        nest = (ast.If, ast.For, ast.While, ast.Try, ast.With, ast.AsyncFor, ast.AsyncWith)
        return max([depth(c, d + isinstance(c, nest)) for c in ast.iter_child_nodes(node)] + [d])

    func_lens = [(getattr(f, "end_lineno", f.lineno) - f.lineno + 1) for f in funcs]
    documented = sum(1 for n in funcs + classes if ast.get_docstring(n))
    annotated = sum(1 for f in funcs if f.returns is not None or any(a.annotation for a in f.args.args))
    return {
        "loc": loc,
        "comment_ratio": comments / max(loc + comments, 1),
        "n_functions": len(funcs),
        "n_classes": len(classes),
        "avg_function_len": sum(func_lens) / len(func_lens) if func_lens else 0.0,
        "max_nesting_depth": depth(tree),
        "docstring_ratio": documented / max(len(funcs) + len(classes), 1),
        "type_hint_ratio": annotated / max(len(funcs), 1),
        "n_statements": sum(isinstance(n, ast.stmt) for n in ast.walk(tree)),
    }


def complexity_metrics(code: str) -> dict:
    from radon.complexity import cc_visit
    from radon.metrics import mi_visit

    blocks = cc_visit(code)
    cc = [b.complexity for b in blocks]
    return {
        "cc_mean": sum(cc) / len(cc) if cc else 0.0,
        "cc_max": max(cc) if cc else 0,
        "maintainability_index": float(mi_visit(code, multi=True)),  # 0-100, radon's definition
    }


def lint_metrics(code: str, n_statements: int) -> dict:
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "snippet.py"
        p.write_text(code, encoding="utf-8")
        out, status = _run_module("pylint", ["--output-format=json", f"--disable={PYLINT_DISABLE}", "--score=n"], p)
        if out is None:
            raise RuntimeError(status)
        msgs = json.loads(out or "[]")
    by_type = Counter(m["type"] for m in msgs)
    # pylint's own native formula (10 - ((5*E + W + R + C) / statements) * 10), clipped at 0
    native = max(0.0, 10.0 - ((5 * (by_type["error"] + by_type["fatal"]) + by_type["warning"] + by_type["refactor"]
                               + by_type["convention"]) / max(n_statements, 1)) * 10.0)
    return {"pylint_error": by_type["error"] + by_type["fatal"], "pylint_warning": by_type["warning"],
            "pylint_refactor": by_type["refactor"], "pylint_convention": by_type["convention"],
            "pylint_native_score": native, "pylint_symbols": dict(Counter(m["symbol"] for m in msgs))}


def security_metrics(code: str) -> dict:
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "snippet.py"
        p.write_text(code, encoding="utf-8")
        out, status = _run_module("bandit", ["-f", "json", "-q"], p)
        if out is None:
            raise RuntimeError(status)
        data = json.loads(out or "{}")
    res = data.get("results", [])
    sev = Counter(r["issue_severity"] for r in res)
    conf = Counter(r["issue_confidence"] for r in res)
    level = 3 if sev["HIGH"] else 2 if sev["MEDIUM"] else 1 if sev["LOW"] else 0  # ordinal, not a weight
    return {"bandit_high": sev["HIGH"], "bandit_medium": sev["MEDIUM"], "bandit_low": sev["LOW"],
            "bandit_high_conf": conf["HIGH"], "security_risk_level": level,
            "bandit_tests": sorted({r["test_id"] for r in res})}


def measure_python(code: str) -> dict:
    """Return ``{"dimensions": {...}, "tool_status": {...}, "label_valid": bool}``. Never raises."""
    dims: dict = {}
    status: dict = {}
    try:
        struct = structural_metrics(code)
        dims.update(struct)
        status["ast"] = "ok"
    except SyntaxError:
        return {"dimensions": {"parses": False}, "tool_status": {"ast": "syntax_error"}, "label_valid": True}
    except Exception as e:  # noqa: BLE001
        return {"dimensions": {}, "tool_status": {"ast": f"failed:{type(e).__name__}"}, "label_valid": False}
    dims["parses"] = True
    for name, fn in (("radon", lambda: complexity_metrics(code)),
                     ("pylint", lambda: lint_metrics(code, struct["n_statements"])),
                     ("bandit", lambda: security_metrics(code))):
        try:
            dims.update(fn())
            status[name] = "ok"
        except Exception as e:  # noqa: BLE001  - tool failure must NOT become a zero label
            status[name] = f"failed:{e}"
    return {"dimensions": dims, "tool_status": status, "label_valid": all(v == "ok" for v in status.values())}

import math

import pytest

from codelens.labeling import quality
from codelens.labeling.quality import measure_python
from codelens.labeling.sandbox import run_python

GOOD = '"""Module."""\n\n\ndef add(first: int, second: int) -> int:\n    """Add."""\n    return first + second\n'
SHELL = '"""M."""\nimport subprocess\n\n\ndef run(cmd):\n    """Run."""\n    return subprocess.call(cmd, shell=True)\n'


def test_tool_failure_is_not_a_zero_label(monkeypatch):
    # Original behaviour: pylint missing -> ACQP 0.0 for perfectly good code.
    monkeypatch.setattr(quality, "_run_module", lambda *a, **k: (None, "failed:timeout"))
    r = measure_python(GOOD)
    assert r["label_valid"] is False
    assert "pylint_native_score" not in r["dimensions"]  # absent (NaN), not 0
    assert r["tool_status"]["pylint"].startswith("failed")


def test_dimensions_are_reported_separately_and_no_composite():
    r = measure_python(GOOD)
    assert r["label_valid"] is True
    d = r["dimensions"]
    assert {"pylint_native_score", "cc_mean", "maintainability_index", "security_risk_level", "docstring_ratio"} <= d.keys()
    assert not any("composite" in k or k == "acqp" for k in d)


def test_security_dimension_sees_what_acqp_missed():
    # Original ACQP scored this 8.9/10 (indistinguishable from clean code).
    assert measure_python(SHELL)["dimensions"]["security_risk_level"] >= 2
    assert measure_python(GOOD)["dimensions"]["security_risk_level"] == 0


def test_syntax_error_is_a_valid_label_not_a_tool_failure():
    r = measure_python("def f(:\n  pass")
    assert r["dimensions"] == {"parses": False} and r["label_valid"] is True


def test_sandbox_refuses_host_execution_by_default(monkeypatch):
    monkeypatch.setattr("shutil.which", lambda _: None)
    res = run_python("print(1)")
    assert res.outcome == "sandbox_error" and not res.usable_as_label


# The next tests execute code on THIS machine; they only run when explicitly opted in (CI uses docker).
@pytest.mark.skipif(not pytest.importorskip("os").environ.get("CODELENS_ALLOW_HOST_EXEC"), reason="opt-in only")
class TestHostExec:
    def test_pass_and_fail_and_env_error(self):
        tests_ok = "from solution import add\n\ndef test_a():\n    assert add(1, 2) == 3\n"
        code = "def add(a, b):\n    return a + b\n"
        assert run_python(code, tests_ok, allow_unsafe_host=True).outcome == "pass"
        assert run_python("def add(a, b):\n    return a - b\n", tests_ok, allow_unsafe_host=True).outcome == "fail"
        assert run_python("import definitely_not_installed_pkg\n", allow_unsafe_host=True).outcome == "env_error"
        assert run_python("while True: pass\n", timeout_s=1, allow_unsafe_host=True).outcome == "timeout"
        assert run_python("input()\n", allow_unsafe_host=True).outcome == "needs_input"

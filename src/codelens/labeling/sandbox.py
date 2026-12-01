"""Isolated execution of untrusted (LLM-generated or web-scraped) code.

The original ``execution_check.py`` ran scraped code with ``subprocess.run([sys.executable, file])`` on the
host. rlimits stop memory bombs and runaway loops, but the snippet still had the researcher's filesystem,
network and credentials (``os.remove``, ``requests.post``, reading ``~/.ssh``). Its own comment admitted
this. Here code runs only inside a locked-down container:

* ``--network none``  ``--read-only``  ``--cap-drop ALL``  ``--security-opt no-new-privileges``
* non-root user, ``--pids-limit``, ``--memory``/``--cpus`` caps, tmpfs scratch, wall-clock kill
* no host mounts except a read-only copy of the snippet + tests

There is deliberately **no silent fallback to host execution**; pass ``allow_unsafe_host=True`` only for a
throw-away VM, and the result is then tagged ``isolation="host"`` so it can be excluded from the results.

Outcome taxonomy separates *environmental* failures (missing package, needs stdin) from *code* failures so the
former never become negative labels.
"""
from __future__ import annotations

import re
import shutil
import subprocess
import sys
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Optional

IMAGE = "codelens-sandbox:latest"  # build: docker build -f docker/sandbox.Dockerfile -t codelens-sandbox:latest .


@dataclass
class ExecResult:
    outcome: str  # pass | fail | syntax_error | runtime_error | timeout | env_error | needs_input | sandbox_error
    isolation: str  # docker | host
    n_passed: Optional[int] = None
    n_failed: Optional[int] = None
    error_type: Optional[str] = None
    stderr_tail: str = ""

    def as_dict(self) -> dict:
        return asdict(self)

    @property
    def usable_as_label(self) -> bool:
        """Environmental/sandbox problems must be dropped, not scored as failures."""
        return self.outcome in {"pass", "fail", "syntax_error", "runtime_error", "timeout"}


_ENV_ERRORS = ("ModuleNotFoundError", "ImportError", "FileNotFoundError", "PermissionError")


def _classify(returncode: int, stderr: str, timed_out: bool) -> tuple[str, Optional[str]]:
    if timed_out:
        return "timeout", "TimeoutExpired"
    if returncode == 0:
        return "pass", None
    last = stderr.strip().splitlines()[-1] if stderr.strip() else ""
    etype = last.split(":")[0].strip() if last else "UnknownError"
    if "EOFError" in stderr:
        return "needs_input", "EOFError"
    if etype == "SyntaxError" or "SyntaxError" in stderr:
        return "syntax_error", "SyntaxError"
    if any(e in etype for e in _ENV_ERRORS):
        return "env_error", etype
    return "runtime_error", etype


def _docker_cmd(workdir: str, cmd: list[str], timeout_s: int, mem_mb: int) -> list[str]:
    return ["docker", "run", "--rm", "--network", "none", "--read-only", "--cap-drop", "ALL",
            "--security-opt", "no-new-privileges", "--pids-limit", "64", "--memory", f"{mem_mb}m",
            "--cpus", "1", "--user", "65534:65534", "--tmpfs", "/tmp:rw,size=64m,noexec",
            "-v", f"{workdir}:/work:ro", "-w", "/work", "-e", "PYTHONDONTWRITEBYTECODE=1",
            IMAGE, *cmd]


def run_python(code: str, tests: Optional[str] = None, timeout_s: int = 10, mem_mb: int = 256,
               allow_unsafe_host: bool = False) -> ExecResult:
    """Run ``code`` (and optional pytest-style ``tests`` importing ``solution``) in isolation."""
    use_docker = shutil.which("docker") is not None
    if not use_docker and not allow_unsafe_host:
        return ExecResult("sandbox_error", "none", error_type="docker_not_found",
                          stderr_tail="Refusing to execute untrusted code on the host.")
    with tempfile.TemporaryDirectory() as td:
        Path(td, "solution.py").write_text(code, encoding="utf-8")
        if tests is not None:
            Path(td, "test_solution.py").write_text(tests, encoding="utf-8")
            inner = ["python", "-m", "pytest", "-q", "-p", "no:cacheprovider", "--tb=line", "test_solution.py"]
        else:
            inner = ["python", "solution.py"]
        cmd = _docker_cmd(td, inner, timeout_s, mem_mb) if use_docker else [sys.executable, *inner[1:]]
        try:
            res = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_s + (20 if use_docker else 0),
                                 cwd=None if use_docker else td, stdin=subprocess.DEVNULL, encoding="utf-8", errors="replace")
            timed_out, rc, err, out = False, res.returncode, res.stderr, res.stdout
        except subprocess.TimeoutExpired:
            timed_out, rc, err, out = True, -1, "", ""
        iso = "docker" if use_docker else "host"
        if tests is not None and not timed_out:
            m_pass = re.search(r"(\d+) passed", out)
            m_fail = re.search(r"(\d+) failed", out)
            npass, nfail = int(m_pass.group(1)) if m_pass else 0, int(m_fail.group(1)) if m_fail else 0
            if rc == 0:
                return ExecResult("pass", iso, npass, nfail)
            if rc == 1 and (nfail or npass):
                return ExecResult("fail", iso, npass, nfail, stderr_tail=out[-300:])
            outcome, et = _classify(rc, err + out, False)
            return ExecResult(outcome, iso, npass, nfail, et, (err + out)[-300:])
        outcome, et = _classify(rc, err, timed_out)
        return ExecResult(outcome, iso, error_type=et, stderr_tail=err[-300:])

"""Credential and PII scanning for prompt/code records.

Replaces ``src/mining/remove_pii.py`` from the original repo. What was wrong there:

* Only keyword-assigned secrets (``api_key = "..."``), AWS ``AKIA`` and GitHub ``gh?_``
  tokens were recognised. Bare provider tokens (Shopify ``shpat_``, Meta ``EAA...``,
  Stripe, OpenAI, Slack, private-key blocks, ...) were never detected.
* The PHONE / CREDIT_CARD patterns matched ordinary long integers in code, and the
  replacement text ``[REDACTED_PHONE]`` broke syntax or changed pylint results, which
  silently contaminated the ACQP labels.
* Redaction (rather than quarantine) was the only policy for credentials, and the
  un-scrubbed text had already been written to ``data/interim``.

Policy implemented here
-----------------------
* ``severity == "credential"``  -> the whole record is **quarantined** (excluded from
  every processed split). We never keep a "redacted" copy of a record that held a live-looking
  secret, because redaction recall is never 100 %.
* ``severity == "pii"``         -> redacted with an identifier-safe placeholder so Python
  still parses (``REDACTED_EMAIL``), and the record stays.
* Findings never store the matched value, only kind, offsets and a salted-hash fingerprint,
  so reports and logs cannot re-leak the secret.

This is a defence-in-depth layer. Run ``gitleaks``/``detect-secrets`` in pre-commit and CI
as well (see ``.pre-commit-config.yaml`` and ``.github/workflows/ci.yml``).
"""
from __future__ import annotations

import hashlib
import math
import re
from collections.abc import Callable, Iterable
from dataclasses import dataclass

CREDENTIAL = "credential"
PII = "pii"


@dataclass(frozen=True)
class Finding:
    kind: str
    severity: str  # CREDENTIAL | PII
    start: int
    end: int
    fingerprint: str  # sha256(salt + value)[:12]; never the value itself


@dataclass(frozen=True)
class _Rule:
    kind: str
    severity: str
    pattern: re.Pattern
    group: int = 0
    validator: Callable[[str], bool] | None = None


def _entropy(s: str) -> float:
    if not s:
        return 0.0
    counts = {c: s.count(c) for c in set(s)}
    n = len(s)
    return -sum(v / n * math.log2(v / n) for v in counts.values())


def _luhn(number: str) -> bool:
    digits = [int(c) for c in re.sub(r"\D", "", number)]
    if not 13 <= len(digits) <= 19:
        return False
    total = 0
    for i, d in enumerate(reversed(digits)):
        if i % 2 == 1:
            d *= 2
            if d > 9:
                d -= 9
        total += d
    return total % 10 == 0


def _valid_ipv4(s: str) -> bool:
    parts = s.split(".")
    if len(parts) != 4 or not all(p.isdigit() and 0 <= int(p) <= 255 for p in parts):
        return False
    # Loopback, unspecified, and common documentation/version-like values are not PII.
    if s.startswith(("127.", "0.0.0.0", "255.", "192.0.2.", "198.51.100.", "203.0.113.")):
        return False
    return True


def _high_entropy_value(s: str) -> bool:
    s = s.strip("'\"")
    if len(s) < 20 or " " in s:
        return False
    placeholder = re.compile(r"(?i)(your|example|changeme|xxx+|<.*>|\{.*\}|\$\{|placeholder|dummy|test|redacted)")
    return not placeholder.search(s) and _entropy(s) >= 3.5


_RULES: list[_Rule] = [
    # --- provider tokens (bare, no keyword needed) -------------------------------------
    _Rule("shopify_token", CREDENTIAL, re.compile(r"\bshp(?:at|ca|pa|ss)_[a-fA-F0-9]{32}\b")),
    _Rule("meta_access_token", CREDENTIAL, re.compile(r"\bEAA[A-Za-z0-9]{20,}\b")),
    _Rule("openai_key", CREDENTIAL, re.compile(r"\bsk-(?:proj-|svcacct-)?[A-Za-z0-9_\-]{20,}\b")),
    _Rule("anthropic_key", CREDENTIAL, re.compile(r"\bsk-ant-[A-Za-z0-9_\-]{20,}\b")),
    _Rule("stripe_key", CREDENTIAL, re.compile(r"\b[sr]k_(?:live|test)_[A-Za-z0-9]{16,}\b")),
    _Rule("github_token", CREDENTIAL, re.compile(r"\b(?:gh[pousr]_[A-Za-z0-9]{36,}|github_pat_[A-Za-z0-9_]{22,})\b")),
    _Rule("gitlab_token", CREDENTIAL, re.compile(r"\bglpat-[A-Za-z0-9_\-]{20,}\b")),
    _Rule("aws_access_key", CREDENTIAL, re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b")),
    _Rule("google_api_key", CREDENTIAL, re.compile(r"\bAIza[0-9A-Za-z_\-]{35}\b")),
    _Rule("slack_token", CREDENTIAL, re.compile(r"\bxox[abprs]-[A-Za-z0-9\-]{10,}\b")),
    _Rule("slack_webhook", CREDENTIAL, re.compile(r"https://hooks\.slack\.com/services/T[A-Z0-9]+/B[A-Z0-9]+/[A-Za-z0-9]+")),
    _Rule("huggingface_token", CREDENTIAL, re.compile(r"\bhf_[A-Za-z0-9]{30,}\b")),
    _Rule("sendgrid_key", CREDENTIAL, re.compile(r"\bSG\.[A-Za-z0-9_\-]{16,}\.[A-Za-z0-9_\-]{16,}\b")),
    _Rule("twilio_key", CREDENTIAL, re.compile(r"\bSK[0-9a-fA-F]{32}\b")),
    _Rule("npm_token", CREDENTIAL, re.compile(r"\bnpm_[A-Za-z0-9]{36}\b")),
    _Rule("jwt", CREDENTIAL, re.compile(r"\beyJ[A-Za-z0-9_\-]{8,}\.eyJ[A-Za-z0-9_\-]{8,}\.[A-Za-z0-9_\-]{8,}\b")),
    _Rule("private_key_block", CREDENTIAL,
          re.compile(r"-----BEGIN (?:RSA |EC |DSA |OPENSSH |PGP )?PRIVATE KEY(?: BLOCK)?-----")),
    _Rule("url_with_credentials", CREDENTIAL,
          re.compile(r"\b[a-z][a-z0-9+.\-]*://[^\s:/@'\"]+:[^\s/@'\"]{3,}@[^\s'\"]+", re.IGNORECASE)),
    _Rule("bearer_token", CREDENTIAL,
          re.compile(r"(?i)\bbearer\s+([A-Za-z0-9_\-\.=]{20,})"), group=1,
          validator=_high_entropy_value),
    # --- keyword-assigned generic secrets (high-entropy literal only) ------------------
    _Rule("generic_secret_assignment", CREDENTIAL,
          re.compile(r"(?i)\b(?:api[_-]?key|secret(?:[_-]?key)?|access[_-]?token|auth[_-]?token|"
                     r"client[_-]?secret|password|passwd|pwd|token)\b[\"']?\s*[:=]\s*[\"']([^\"'\s]{8,})[\"']"),
          group=1, validator=_high_entropy_value),
    # --- PII ---------------------------------------------------------------------------
    _Rule("email", PII, re.compile(r"\b[A-Za-z0-9._%+\-]+@[A-Za-z0-9\-]+(?:\.[A-Za-z0-9\-]+)*\.[A-Za-z]{2,}\b"),
          validator=lambda s: not s.lower().endswith(("@example.com", "@example.org", "@test.com", "@localhost"))),
    _Rule("ipv4", PII, re.compile(r"(?<![\d.])(?:\d{1,3}\.){3}\d{1,3}(?![\d.])"), validator=_valid_ipv4),
    _Rule("credit_card", PII, re.compile(r"(?<![\d])(?:\d[ \-]?){13,19}(?![\d])"), validator=_luhn),
    # Phone numbers: require a leading '+' country code OR classic separators. Bare digit
    # runs (very common in code) are deliberately NOT matched.
    _Rule("phone", PII, re.compile(r"(?<![\w.])(?:\+\d{1,3}[ \-.]?)?(?:\(\d{2,4}\)[ \-.]?|\d{2,4}[ \-.])\d{3,4}[ \-.]\d{3,4}(?![\w.])"),
          validator=lambda s: 9 <= len(re.sub(r"\D", "", s)) <= 15 and bool(re.search(r"[+()\- .]", s))),
    _Rule("us_ssn", PII, re.compile(r"(?<![\d\-])\d{3}-\d{2}-\d{4}(?![\d\-])")),
]


def scan(text: str, salt: str = "codelens") -> list[Finding]:
    """Return findings in ``text``. Overlapping matches are resolved credential-first."""
    found: list[Finding] = []
    for rule in _RULES:
        for m in rule.pattern.finditer(text):
            value = m.group(rule.group)
            if rule.validator and not rule.validator(value):
                continue
            start, end = m.span(rule.group)
            fp = hashlib.sha256((salt + value).encode("utf-8")).hexdigest()[:12]
            found.append(Finding(rule.kind, rule.severity, start, end, fp))
    # resolve overlaps: credentials win, then longer span
    found.sort(key=lambda f: (f.severity != CREDENTIAL, -(f.end - f.start), f.start))
    kept: list[Finding] = []
    for f in found:
        if all(f.end <= k.start or f.start >= k.end for k in kept):
            kept.append(f)
    return sorted(kept, key=lambda f: f.start)


def redact(text: str, findings: Iterable[Finding] | None = None) -> str:
    """Replace each finding with an identifier-safe placeholder (``REDACTED_EMAIL``).

    The placeholder contains only ``[A-Z_]`` so a redacted string literal stays a valid
    string literal and a redacted bare token stays a valid identifier.
    """
    findings = sorted(findings if findings is not None else scan(text), key=lambda f: f.start, reverse=True)
    for f in findings:
        text = text[: f.start] + "REDACTED_" + f.kind.upper() + text[f.end:]
    return text


@dataclass(frozen=True)
class RecordVerdict:
    quarantined: bool
    prompt_findings: tuple[Finding, ...]
    code_findings: tuple[Finding, ...]
    prompt_clean: str
    code_clean: str

    @property
    def summary(self) -> dict:
        def agg(fs):
            out: dict[str, int] = {}
            for f in fs:
                out[f.kind] = out.get(f.kind, 0) + 1
            return out
        return {"quarantined": self.quarantined, "prompt": agg(self.prompt_findings), "code": agg(self.code_findings)}


def process_record(prompt: str, code: str) -> RecordVerdict:
    """Apply the quarantine/redaction policy to one prompt-code pair."""
    pf, cf = scan(prompt), scan(code)
    quarantined = any(f.severity == CREDENTIAL for f in (*pf, *cf))
    pii_p = [f for f in pf if f.severity == PII]
    pii_c = [f for f in cf if f.severity == PII]
    return RecordVerdict(
        quarantined=quarantined,
        prompt_findings=tuple(pf),
        code_findings=tuple(cf),
        # When quarantined we still return redacted text for *human review of the finding only*;
        # callers must not write quarantined records to data/processed.
        prompt_clean=redact(prompt, pf if quarantined else pii_p),
        code_clean=redact(code, cf if quarantined else pii_c),
    )

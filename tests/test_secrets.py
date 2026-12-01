"""Secret-redaction tests.

IMPORTANT: fake tokens are assembled at runtime from fragments. Never paste a realistic-looking
token literal into a test file: GitHub push protection (and our own gitleaks hook) will flag it,
which is exactly how the original incident was discovered.
"""
import ast

import pytest

from codelens.security.secrets import CREDENTIAL, PII, process_record, redact, scan


def _fake(prefix: str, body: str, n: int) -> str:
    return prefix + (body * n)[:n]


CREDENTIAL_CASES = {
    "shopify": "shp" + "at_" + "a1" * 16,
    "meta": "EA" + "AB" + "x9" * 30,
    "openai": "sk" + "-" + "Ab3" * 15,
    "anthropic": "sk" + "-ant-" + "Zy9" * 15,
    "stripe": "sk" + "_live_" + "Q7" * 12,
    "github": "gh" + "p_" + "k2" * 20,
    "aws": "AK" + "IA" + "ABCDEFGH12345678",
    "google": "AI" + "za" + "Sy" * 17 + "A",
    "slack": "xo" + "xb-" + "1234567890-" + "abcdEFGH" * 3,
    "hf": "hf" + "_" + "Ab" * 20,
    "jwt": "ey" + "J" + "hbGciOiJIUzI1NiJ9" + ".ey" + "J" + "zdWIiOiIxMjM0NTY3ODkwIn0" + "." + "dBjftJeZ4CVPmB92K27uhbUJU1p1r",
}


@pytest.mark.parametrize("name,token", CREDENTIAL_CASES.items())
def test_bare_provider_tokens_are_detected(name, token):
    # The original scrubber missed these when they were NOT assigned to a keyword variable.
    for template in ("{t}", "headers = {{'X-Token': '{t}'}}", "see: {t} for access"):
        text = template.format(t=token)
        fs = scan(text)
        assert any(f.severity == CREDENTIAL for f in fs), (name, template)


def test_private_key_block_detected():
    assert any(f.kind == "private_key_block" for f in scan("-----BEGIN RSA " + "PRIVATE KEY-----\nabc\n"))


def test_findings_never_contain_the_secret_value():
    tok = CREDENTIAL_CASES["shopify"]
    f = scan(f"t='{tok}'")[0]
    assert tok not in repr(f)
    assert len(f.fingerprint) == 12


def test_record_with_credential_is_quarantined():
    v = process_record("use my store", f"TOKEN = '{CREDENTIAL_CASES['meta']}'")
    assert v.quarantined
    assert CREDENTIAL_CASES["meta"] not in v.code_clean


def test_pii_only_record_is_redacted_not_quarantined():
    v = process_record("mail jane.doe@corp.io", "x = 1")
    assert not v.quarantined
    assert "jane.doe@corp.io" not in v.prompt_clean


def test_redaction_preserves_python_syntax():
    code = "ip = '10.20.30.40'\nowner = 'jane.doe@corp.io'\nprint(ip, owner)\n"
    v = process_record("p", code)
    ast.parse(v.code_clean)  # must not raise


@pytest.mark.parametrize("benign", [
    "x = 1234567890123",                # long int (old CREDIT_CARD/PHONE regex mangled this)
    "version = (1, 2, 3, 4)",
    "ip = '127.0.0.1'",
    "total = 0\nfor i in range(10): total += i",
    "password = input('Password: ')",   # keyword but no literal
    "api_key = 'YOUR_API_KEY_HERE'",     # placeholder
    "token = 'test-token-value-1234'",   # placeholder-like
])
def test_benign_code_is_untouched(benign):
    assert scan(benign) == []


def test_luhn_valid_card_flagged_invalid_not():
    assert any(f.kind == "credit_card" for f in scan("card 4242 4242 4242 4242"))
    assert not any(f.kind == "credit_card" for f in scan("card 4242 4242 4242 4241"))


def test_redact_is_idempotent():
    text = "contact bob@corp.io"
    once = redact(text)
    assert redact(once) == once

# Incident: credentials committed via mined data (template — complete the TODOs)
Detected: GitHub push protection flagged 1 Shopify token and 2 Facebook (Meta) tokens (date TODO). Cause: `remove_pii.py` had no rule for bare provider tokens (reproduced in `tests/test_secrets.py`).
Exposure: tokens came from third-party public chat logs (not the team's own credentials) — TODO confirm; they may still be live and belong to strangers.

## Actions (check off with dates)
1. [ ] Confirm the push was blocked / which commits & branches ever contained the values (`git log -S<fragment> --all`; do not paste the full secret anywhere).
2. [ ] If any value reached a remote, fork, CI log, Colab/Drive upload, notebook output or release artifact → treat as disclosed.
3. [ ] Credentials belong to unknown third parties → cannot rotate; **delete the records**, do not attempt to use or validate the tokens. If a provider offers abuse reporting for leaked tokens, use it; tell your supervisor.
4. [ ] Purge history: `git filter-repo --replace-text <(printf 'LITERAL==>REDACTED\n')` (or drop the file), force-push, ask collaborators to re-clone, delete forks/caches; contact GitHub support to clear cached views if it was pushed.
5. [ ] Scan everything: `gitleaks detect --log-opts="--all" --redact`, `detect-secrets scan --all-files`, plus `grep` over `data/`, notebooks (including outputs), logs, Colab/Drive copies, HF uploads, extension `dist/*.map`.
6. [ ] Re-run the new `security/secrets.py` over all raw/interim/processed data; quarantine (not redact) hits; record counts per kind in the dataset card (counts only, never values).
7. [ ] Enable GitHub secret scanning + push protection; pre-commit hooks (`.pre-commit-config.yaml`); CI `gitleaks` job (included).
8. [ ] Delete `data/interim/*` and unscrubbed pass files; the pipeline now scrubs/quarantines **before** any write.
Residual risk: regex+entropy detection has <100% recall; novel token formats and secrets split across lines can pass. Mitigation: never publish raw text; release only derived features, hashes, and aggregate labels; keep the raw corpus private.
Lessons: tests must construct fake tokens at runtime (see test file) so the repo itself never contains realistic secrets.

# CodeLens — research edition
Question: *can the expected correctness, quality, security risk and reliability of AI-generated code be estimated from the developer prompt before generation?*
Targets are prompt-level **distributions** (pass-rate k/n over repeated generations, means, variance), never a claim that a prompt determines quality.

**Status: infrastructure + audit, not results.** No experiment in this repo has been run on real data; `docs/AUDIT.md` lists what is verified vs unverified in the legacy project. All numbers in the thesis must come from `results/ledger.jsonl`.

| Path | What |
|---|---|
| `docs/AUDIT.md` | file-level findings, repair plan |
| `docs/PREREGISTRATION.md` | hypotheses/analysis plan to lock before test evaluation |
| `src/codelens/security/` | secret/PII quarantine (replaces `remove_pii.py`) |
| `src/codelens/data/` | extraction, language/task tagging, near-dup clustering, leakage-safe splits |
| `src/codelens/labeling/` | multi-dimensional measures (no composite), Docker sandbox |
| `src/codelens/models/`, `training/` | M1 fix, heads/losses, M2–M5/M7 trainer (needs torch), M6 probe |
| `src/codelens/evaluation/` | group bootstrap CIs, paired tests, Holm, power, calibration, human agreement, ledger |
| `extension/src/` | fixed status-bar scale bug, calibrated-estimate display |
| `docs/INCIDENT_REPORT.md`, `ETHICS_AND_USER_STUDY.md`, `DATASET_CARD.md`, `HUMAN_ANNOTATION_RUBRIC.md`, `RELATED_WORK.md`, `RUNBOOK.md` | process documents |
Quick start: `pip install -e ".[dev]" && make test` (torch-dependent tests skip without torch). See `docs/RUNBOOK.md`.

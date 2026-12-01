# CodeLens repository audit (input: `project.zip`, audited 2026-12-01)

**Scope and honesty note.** The zip contains source, `results/` (4 CSV tables, `predictions.json`, 4 PNGs) and the extension
(`node_modules` excluded from review). It does **not** contain: `data/`, `.git` history, checkpoints, the Design Project report, or
`test.csv`. Therefore: metrics cannot be recomputed from labels, Git history and datasets could not be scanned, and report text
was not reviewed. Everything below is tagged **[VERIFIED]** (I ran it / computed it from files in the zip) or **[UNVERIFIED]**.

## 1. Architecture map
| Stage | Original files | Notes |
|---|---|---|
| Ingest | `mining/load_corpora.py`, `normalize.py` | streams the *first N rows* (not a random sample) |
| Extract/filter | `filter_pairs.py`, `filter_classifier.py` (16-example seed TF-IDF), `deduplicate.py` | code-only O(n²) dedup |
| Privacy | `remove_pii.py` | regex; ran *after* raw text was written to `data/interim` |
| Label | `labeling/acqp.py`, `static_analysis.py`, `execution_check.py` | pylint/bandit/radon → one scalar |
| Split | `eval/split_dataset.py` | by `conversation_id` only |
| Models | `models/teacher` (DistilBERT+CodeBERT, CLS), `models/student` (DistilBERT), `eval/baseline_models.py` (M1) | 1 epoch, batch 2, no seed, no val use |
| Serve/UI | `student/serve.py`, `serve_mock.py`, `extension/` | localhost FastAPI + VS Code webview |
| Deploy/CI | none | no CI, no secret scan |

## 2. Findings (ordered by severity)
### Critical
1. **[VERIFIED] Secret scrubber misses bare tokens.** Of 6 synthetic provider tokens (Shopify `shpat_`, Meta `EAA…`, OpenAI `sk-`, Stripe, Slack, PEM header) the old `scrub()` flagged only the Slack one — and as a *PHONE*. Root cause of the push-protection incident. Replaced by `security/secrets.py` (quarantine policy; 25 tests).
2. **[VERIFIED by code reading] Untrusted code runs on the host** (`execution_check.py`: `subprocess.run([sys.executable, file])`, rlimits only; no network/filesystem isolation; Windows has no limits at all). Replaced by `labeling/sandbox.py` (Docker, `--network none`, read-only, caps dropped, no host fallback).
3. **[VERIFIED] Tool failure becomes label 0.** `features.get("pylint_score") or 0.0`: with pylint/bandit/radon absent, good code gets **ACQP = 0.0**. The reported 39/92 (42%) zero labels are therefore uninterpretable until re-labelled with failure tracking. [UNVERIFIED which of the 39 are real vs tool failures — needs the data.]
4. **[VERIFIED] PII scrubber corrupts code before labelling.** `x = 1234567890123` → `x = [REDACTED_PHONE]`; `'192.168.1.1'` → `[REDACTED_IPV4]`; long digit runs match CREDIT_CARD. Placeholders create undefined names / syntax errors that pylint penalises, so scrubbing **changes labels**. (Fixed: Luhn check, strict phone shape, identifier-safe placeholders.)
5. **[VERIFIED] Fence regex corrupts extraction.** ```` ```c++ ```` / ```` ```c# ```` fences are not matched; the closing fence of one block pairs with the opening of the next. Input `"```c++…``` and ```python…```"` returned `[("unknown","and")]` — prose as "code", and the real Python block lost. [UNVERIFIED how many of the 606 pairs are affected; `language=unknown` is 207/606 = 34%, consistent with heavy untagged/misparsed blocks.]

### High (validity of conclusions)
6. **[VERIFIED] n is far too small for any claim.** 92 labelled, 12 test. Fisher-z 95% CIs at n=12: M4 Pearson 0.62 → [0.07, 0.88]; M5 0.27 → [−0.36, 0.73]; M5 Spearman 0.11 → [−0.49, 0.65]. M4 vs M5 are statistically indistinguishable, and so is M5 vs zero.
7. **[VERIFIED] M5 is nearly a constant predictor.** M5 predictions: min 2.42, max 2.74, std 0.107; M4: std 0.096. Mean ACQP is 4.135 (σ 4.06, 42% zeros). A train-mean baseline was never reported; with MAE 3.99 vs σ≈4 the models do not demonstrably beat it. [UNVERIFIED exactly — needs test labels.]
8. **[VERIFIED] M1 range bug.** Predictions −108.4…27.3 on a 0–10 target (MAE 14.97). Causes: `cross_val_predict` on the **12-row test file** (never trained on train), unscaled features, Ridge extrapolation, no clipping. Fixed in `models/baselines.py`.
9. **[VERIFIED] "M3 code-only" is not a model.** `teacher.evaluate --code_only` blanks the prompt tokens of the *jointly trained* M4. That is an input-ablation of M4 under distribution shift (hence Pearson −0.34), not a code-only CodeBERT trained for the task. M3 must be trained separately (`train_text.py --model M3`).
10. **[VERIFIED by code reading] Distillation cannot help as implemented.** `distill.py` distils from teacher predictions **on the teacher's own training rows** (target = 0.7·teacher + 0.3·label). An in-sample teacher ≈ the labels, so the soft target carries no extra information. Requires out-of-fold teacher predictions (`make_oof_teacher`). Also `torch.load` without `weights_only=True` in `distill.py`/`serve.py` (pickle execution risk).
11. **[VERIFIED] ACQP measures lint-cleanliness, not quality.** Stub `is_prime → True` scored 8.9; `subprocess.call(shell=True)` scored 8.9; clean typed code 9.9. Execution result is collected but never used, contradicting the README. `config.py` severity weights are dead code; `acqp.py` hard-codes different ones.
12. **[VERIFIED by code reading] Leakage routes.** Split key is `conversation_id` only → same/near-identical prompt in different conversations, same code under different prompts, same user (`hashed_ip` exists in WildChat) can straddle splits. Multiple code blocks per answer become separate rows sharing one prompt. [UNVERIFIED actual leak counts.] README commands train on the *whole* labeled file (`labeled_pairs.jsonl`, a path/format that no longer exists) rather than `train.csv`; if followed literally the "test" set was in training. [UNVERIFIED what was actually run.]
13. **[VERIFIED] Reporting.** `make_report_assets.py` hard-codes the pass-through funnel; `predictions.json` alignment to `test.csv` rows is implicit (no IDs); no seeds anywhere in torch code (`RANDOM_SEED` only used by sklearn/split); no val usage, 1 epoch, batch 2.
14. **[VERIFIED] Funnel is WildChat-only.** `pass_through.csv` starts at "Pull (WildChat raw) 5000"; no ShareGPT row, although README/abstract describe both. The 5000 are the first 5000 streamed rows (temporal/order bias).
15. **[VERIFIED] Internal consistency checks that did pass:** 92 labelled = 91 `python` + 1 `py`; 69+11+12 = 92; 11/92 = 11.96%; `predictions.json` has 12 entries per model. M1's reported RMSE 33.9 is consistent with its −108 prediction.

### Medium / low
16. **[VERIFIED] Extension scale bug.** `statusBar.ts` bands use 0–1 (0.7/0.4) while the model/panel use 0–10 (6.5/4.0): the status bar says "Strong prompt" for any score ≥0.7 (the student outputs ≈2.7 → "Strong" bar vs "Weak" panel). `serve_mock.py` returns 0.1–0.95, a different scale, so demos with the mock mislead. "Apply Suggestions" is a no-op. Suggestions are regex heuristics unrelated to the model. Fixed `statusBar.ts`/`scorer.ts` here.
17. `.gitignore` begins with a PowerShell here-string artefact (`@"` … `"@ | Set-Content .gitignore`) and lacks `.env`, `*.pt`, `results/` raw predictions. `extension/dist` and `node_modules` shipped in the zip (69 MB; dependency audit needed).
18. Mixed French/English comments; `README` points to `data/interim/*.jsonl` that code no longer reads; `scripts/test_setup.py` requires a Hugging Face login to "pass".
19. **Provenance/licence.** WildChat-1M is ODC-BY, PII-anonymised with Presidio, and carries `hashed_ip`, `model`, `redacted`, `toxic` fields (verified on the dataset card) — good for user-level grouping and a GPT-3.5 vs GPT-4 generalisation test. The ShareGPT mirror cards say the data was "allegedly scraped" with no PII removal; I recommend **dropping ShareGPT from anything published**. All responses were produced by OpenAI models: check OpenAI terms before any redistribution of code, and note the generator is a confound.

## 3. Baseline reproduction status
| Reported | Status |
|---|---|
| 92 labelled / 12 test / 69-11-12 split | consistent with files; **labels not available** |
| M1 MAE 14.97, RMSE 33.94 | consistent with `predictions.json` shape (the −108 outlier), **not recomputable** |
| M3/M4/M5 MAE ≈3.9–4.0 | **UNVERIFIED** (needs `test.csv`) |
| "Distillation works" | **not supported** (items 6, 7, 10) |
Action: run `scripts/reproduce_baseline.md` steps on your machine with the original `test.csv`; any number not regenerated stays out of the thesis.

## 4. Prioritised repair plan
**P0 (this week):** (a) rotate/revoke the three tokens, scan full Git history, `git filter-repo` if needed, force-push, GitHub secret-scanning + push protection on (`INCIDENT_REPORT.md`); (b) install pre-commit + CI scanning (included); (c) never run the old `execution_check.py` again; (d) freeze old results as `legacy/` and stop citing them.
**P1:** re-extract with `data/extract.py`; re-scrub with `security/secrets.py`; build groups + splits with `data/split.py`; re-label with `labeling/quality.py` (+ sandbox for tests).
**P2:** controlled prompts with repeated generations (pass-rate targets) — the only route to ≥ thousands of valid labels with real correctness.
**P3:** train M2–M7 with 5 seeds, group-CV, trivial baselines; pre-register (`PREREGISTRATION.md`) *before* touching the test split.
**P4:** human annotation (≥2 raters), then user study (needs ethics/supervisor approval first).

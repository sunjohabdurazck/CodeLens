# Pre-registration (lock this file with a signed git tag BEFORE any model is evaluated on the test split)

Status: DRAFT — fill every `TODO`, commit, tag `prereg-v1`, then never edit (amend via `prereg-v1.1` with a changelog).

## Research question
Can the expected correctness, quality/maintainability, security risk and reliability (variance across repeated generations) of
AI-generated code be estimated from the developer prompt alone, before generation, better than trivial and simple baselines?
Not claimed: that a prompt determines code quality. Targets are prompt-level *distributions* (pass-rate k/n, mean, variance).

## Data and units
Unit of analysis = prompt group (all generations/rows linked by conversation, user, prompt-cluster or code-cluster).
Primary data: controlled prompts (TODO source/licence, contamination check) × TODO generators × n_gen ≥ 5 generations at fixed temperature.
Secondary (observational): WildChat-1M (ODC-BY) Python subset, execution-only labels, reported separately.
Splits: `configs/experiment.yaml`, manifest hashes committed. Test split opened once, after this tag.

## Primary hypotheses (confirmatory; Holm-corrected over this family, α=0.05, two-sided)
- H1: M2 (prompt-only) beats the train-mean predictor on held-out pass-rate: ΔMAE>0 (paired group bootstrap).
- H2: M5 (distilled) vs M2: ΔBinomial-NLL or ΔMAE ≠ 0 (same arch/seed/hparams, only the KD term differs).
- H3: M4 (prompt+code) vs M5: loss from removing code (descriptive effect size + CI; no direction asserted).
- H4: M1 vs M2: pretrained encoder vs hand-crafted features.
- H5: M5 or M7 vs M6 (frozen LLM probe).
Everything else (per-task, per-language, ablations, calibration by bin, error analysis) is **exploratory** and labelled so.

## Metrics
Pass-rate: MAE, Brier, Binomial NLL, ROC-AUC/PR-AUC for tier "pass-rate ≥ τ" (τ fixed here: TODO), ECE (10 bins).
Continuous: MAE, RMSE, Spearman, Pearson, R², 90% interval coverage + width. Always alongside train-mean and train-median baselines.
Uncertainty: group bootstrap (2000+ resamples), 95% CI; paired comparisons via paired group bootstrap, Holm over H1–H5.
Seeds: 5 (11,22,33,44,55); report mean ± SD across seeds and the CI over groups; the headline number is the seed-mean prediction.

## Sample size (planning arithmetic, not results)
Normal approximation: detecting a standardised paired loss difference d needs n ≈ (2.8/d)² groups at α=.05, power .8 →
d=0.5: 32; d=0.3: 88; d=0.2: 197. Detecting a true correlation r vs 0: r=.5: 30; .4: 47; .3: 85; .2: 194.
The SD of paired loss differences must be re-estimated from a PILOT (`pilot_sd_of_loss_difference`) and n re-planned; target test set
= max(planned n, 300 groups) TODO final. If fewer groups are achievable, downgrade claims to "pilot" and say so in the abstract.

## Exclusions / stopping
Exclude: quarantined (secret) records; label_valid=False; sandbox/env errors; non-Python (primary). Exclusions counted in the funnel table.
No test-set peeking; hyper-parameters chosen on val/inner-CV only. Failed or negative results are reported.

## Deviations log
(append dated entries here; every deviation must be disclosed in the thesis)

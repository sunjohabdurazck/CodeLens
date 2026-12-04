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

## Amendment v2 (effective freeze tag: prereg-v2)
Deviation log: tag prereg-v1 was created earlier, before this confirmatory plan was finalised. It does not freeze the analysis below and was not moved. The analysis is frozen by tag prereg-v2, created before any model scored the confirmatory data.
Confirmatory set: WildChat sample B (seed 14, conversations disjoint from sample A). After removing users present in A (1,908 -> 1,305 rows) and 11 near-duplicate prompts (similarity >= 0.8; no near-duplicate code), n = 1,294 rows, 736 groups, 224 positives for "any Bandit finding" (17.3%). See docs/confirmatory_manifest.json (SHA-256 of the data file).
Training data: all 672 rows of sample A. Exploration on A (n=572, 94 positives): TF-IDF AUC 0.726 [0.664, 0.786]; keyword rule 0.684 [0.612, 0.753]; paired difference +0.043 [-0.021, +0.107]; excluding B113-only 0.678 vs 0.617, difference +0.061 [-0.026, +0.150].
H1: TF-IDF AUC for "any finding" > 0.5 (lower bound of the 95% group-bootstrap CI > 0.5).
H2: TF-IDF AUC exceeds the keyword rule's, "any finding" (paired group bootstrap).
H3: same as H2 on records excluding those whose only finding is B113. H2 and H3 are Holm-corrected together.
Expected precision (rough, not a power calculation): AUC interval half-width about 0.04-0.05; the H2/H3 intervals may be as wide as the effect seen in exploration, so an inconclusive result is realistic and will be reported as such.
Limitations: user-level filtering removed about 32% of candidate rows and biases B toward users absent from A; one generator family; Bandit "any finding" includes low-severity rules; no tests exist, so nothing here measures correctness.
Frozen files: configs/frozen_confirmatory.yaml, scripts/confirmatory_eval.py, docs/confirmatory_manifest.json, this file. The script refuses to run if any differs from the tag.

## Amendment v3 (effective freeze tag: prereg-v3): confirmatory test of the final model on WildChat sample C
Deviation log (4 Dec 2026): a git tag named prereg-v3 was created by mistake before sample C had been filtered and before this amendment was committed. It pointed at commit a40b4c3, which contains none of the frozen files; no sample C data had been filtered or scored. It was never pushed; it was deleted and re-created on the commit containing this amendment.
Sample C (seed 15) has conversations disjoint from A and B. It was built after the prereg-v2 results were known.
Confirmatory set: 1673 rows after the build; 862 after removing users present in A or B; 16 rows with near-duplicate prompts and 1 with near-duplicate code (similarity >= 0.8, versus A and B) removed; final n = 845 rows, 516 groups, 144 positives for "any Bandit finding". See docs/confirmatory_c_manifest.json.
Primary model: word (1-2 gram) + char_wb (3-5 gram) TF-IDF, min_df 3, sublinear tf, unweighted logistic regression (C=1), trained on all rows of sample A (672) and the confirmatory subset of B (1,294). It was chosen over a word-only model in exploratory pooled CV (AUC 0.769 vs 0.746; paired +0.023 [+0.015, +0.032]). That was a selection among two variants on the same data, so it is optimistic and is tested here.
H1: the primary model's AUC for "any finding" has a 95% group-bootstrap lower bound above 0.60.
H2a/H2b/H3: the primary model beats (paired group bootstrap on AUC) the keyword count rule, a log-length logistic regression, and the prereg-v2 word-only balanced model trained on the same data. Holm correction over these three.
Descriptive only: Brier score versus the constant training-prevalence predictor, ECE, top-10/20/30% precision and recall, per-rule recall at the top 20% (rules with >= 20 positives), AUC excluding B113-only records.
Not claimed: per-task results, correctness, maintainability, other generators, or that Bandit findings are real vulnerabilities.
Limitations: user-level filtering biases C toward users absent from A and B; one generator family; Bandit "any finding" includes low-severity rules; one generation per prompt.
Frozen files: configs/frozen_confirmatory_c.yaml, scripts/confirmatory_eval_c.py, docs/confirmatory_c_manifest.json, this file. The script refuses to run if any differs from tag prereg-v3.

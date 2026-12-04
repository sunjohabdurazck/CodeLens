# Dataset Card

**Sources.** (a) Controlled prompts: Not used (observational only); (b) WildChat-1M (allenai, ODC-BY; already Presidio-anonymised; fields used: `conversation_hash`, `model`, `language`, `hashed_ip`, `redacted`, `toxic`). ShareGPT mirrors: **excluded** (provenance/PII; see AUDIT §19).
**Collection.** Random sample (seeded) — not first-N streaming. 
**Filtering funnel.** per-stage counts are in docs/funnel_sample_A.json and docs/funnel_sample_B.json (copied from the build output; counts only).
**Privacy.** `security/secrets.py` quarantine/redact; counts by kind included below; raw text never published; no explicit language filter (the English request-keyword filter in extract.py removes most non-English prompts); `toxic=True` excluded.
**Labels.** Dimensions (not a composite): pass_rate (not available in the observational data; planned for a controlled set), maintainability_index (radon), pylint_native_score, cc_mean/max, security_risk_level (bandit ordinal 0-3), reliability (variance/agreement across n_gen). Tool failures = missing, never 0. Execution-only label for observational data = weak signal, stated as such.
**Splits.** group-aware (conversation, user hash, prompt cluster, code cluster); seed/hashes in `data/processed/split_manifest.json`.
**Known limitations.** Generator = OpenAI models in WildChat (confound); Python only for tests; heuristic language/task labels; benchmarks may be in generator training data; English-dominant.
**Intended use.** Research on pre-generation estimation of code outcomes. **Not** for judging individual developers, or as evidence of functional correctness of any specific code.

## Dataset Summary

### Sample A (Exploratory)
- **Source:** WildChat-1M (seeded random sample, seed 13, 50,000 conversations)
- **Raw conversations:** 50,000
- **Extracted prompt/code pairs:** 2,528
- **Kept after filtering:** 672 (yield ≈ 1.3%)
- **Records quarantined for credential-like strings:** 16 (24 findings by kind)
  - 14 generic API-key assignments
  - 5 OpenAI keys
  - 1 Google API key
  - 2 Hugging Face tokens
  - 2 Meta access tokens
- **Split:** 472 train / 100 val / 100 test (70/15/15; groups link conversation, user hash, and prompt/code near-duplicates)

### Sample B (Confirmatory, seed 14)
- **Source:** WildChat-1M (seed 14, 150,000 conversations; 139,558 after removing overlap with A by conversation_hash)
- **Raw conversations:** 139,558
- **Extracted prompt/code pairs:** 6,993
- **Kept after filtering:** 1,908 (yield ≈ 1.4%)
- **Records quarantined for credential-like strings:** 48 (80 findings by kind, incl. 2 email and 2 IPv4 findings inside quarantined records)
  - 47 generic API-key assignments
  - 12 OpenAI keys
  - 10 URL-with-credentials
  - 4 JWT tokens
  - 2 email addresses
  - 2 Google API keys
  - 2 IPv4 addresses
  - 1 Meta access token
- **Split:** 1,338 train / 285 val / 285 test (internal split unused; the confirmatory analysis uses the filtered subset below)

### Confirmatory subset (frozen for prereg-v2)
- **After user-level filtering:** 1,305 rows (removed 603 rows whose user_hash overlapped Sample A)
- **After prompt near-duplicate filtering:** 1,294 rows (dropped 11 near-duplicates, similarity ≥ 0.8)
- **Groups:** 736 (connected components of conversation, user and near-duplicate links)
- **Positive class (any Bandit finding):** 224 rows (17.3%)

### Limitations
1. **Observational data:** No ground-truth correctness labels. Bandit findings measure *potential* security risk, not code execution behavior.
2. **User-level filtering:** Removing users present in Sample A biases Sample B toward users not represented in the exploratory set.
3. **Single generator family:** Both samples come from WildChat-1M, which contains multi-model conversations from one collection window. Transfer to other generator families is untested.
4. **Bandit specificity:** "Any finding" includes low-severity rules (e.g., B113 missing timeout). Results excluding B113-only are reported separately.
5. **No hidden tests:** This pipeline does not evaluate whether generated code is functionally *correct* — only whether it is maintainable and free of common security smells. Step 9 (controlled generation with hidden tests) would be required to measure pass rate.
6. **Ceiling effect on maintainability:** 38% of records have maintainability_index = 100 (Radon's cap for short snippets), making it a length-dominated metric (Spearman −0.73 with LOC).


## Provenance
- WildChat-1M (Hugging Face `allenai/WildChat-1M`, main branch) revision at check time, 3 Dec 2026: `7d6490e462285cf85d91eabea0f9a954fbddcd1f`. The `datasets` library reported version 0.0.0, so this hash is the reference.
- Sample A file downloaded: 2026-12-02. Sample B file downloaded: 2026-12-03.
- Quarantine precision: some `generic_secret_assignment` quarantines may be placeholder passwords rather than real secrets; precision has not been measured.

### Sample C (second confirmatory test, seed 15)
- Source: WildChat-1M, seeded random sample of 150,000 conversations; 114,396 after removing conversations already used in A or B.
- Extracted prompt/code pairs: 5,908; kept after filtering: 1,673; records quarantined for credential-like strings: 35 (findings by kind in docs/funnel_sample_C.json).
- Confirmatory subset: 862 rows after removing users present in A or B; 845 after removing near-duplicate prompts (16) and code (1); 516 groups; 144 positives for "any Bandit finding" (17.0%).
- The user filter removed about 49% of rows and 48% of positives, so the positive rate is similar before and after; the user mix is still biased toward users absent from A and B.

# Chapter 2: Related Work

## 2.1 Pre-Generation Code Quality Estimation
PreMaQ (Nguyen et al., 2024) is the closest prior work: it trains a small language model to predict code maintainability using white-box access to the generator's internal activations. This is effective but requires the generator's weights. Our work is complementary: we only use the prompt text, making our method applicable to closed-source models (GPT-4, Claude, Gemini) where white-box access is unavailable. We also evaluate on a larger, real-world dataset (WildChat) rather than curated benchmark prompts.

## 2.2 Post-Generation Code Security Detection
Post-generation detection is well-studied. Tools like Bandit, Semgrep, and CodeQL analyze generated code for vulnerabilities. LLM-based reviewers (e.g., CodeRabbit, Qodo) apply a second model to critique the output. These approaches are effective but require the code to already exist. We show that a substantial fraction of the signal in Bandit findings can be anticipated from the prompt alone, enabling earlier intervention.

## 2.3 Prompt-Based Code Generation Benchmarks
HumanEval (Chen et al., 2021), MBPP (Austin et al., 2021), and HumanEval+ (Liu et al., 2023) evaluate functional correctness of generated code against hidden tests. These benchmarks measure pass rate (fraction of tests passed), not security. Our work complements them: we measure static analysis dimensions, which are orthogonal to test pass rate. Future work should measure both to quantify the correlation between security and correctness.

## 2.4 Preregistration in ML and Software Engineering
Preregistration — committing to a hypothesis and analysis plan before seeing evaluation data — is standard in psychology and clinical research but rare in ML. Recent papers (e.g., "The Replication Crisis in ML", Kapoor & Narayanan, 2023) call for preregistered evaluation as a way to reduce p-hacking and improve scientific quality. We implement preregistration via git tags and a frozen evaluation script that refuses to run if the tag does not match the current files.

## 2.5 Datasets
WildChat-1M (Zhao et al., 2024) contains over 1 million real-world multi-turn conversations with LLMs, collected from a public API. It is licensed under ODC-BY and anonymized with Presidio. We use it as the source of our three samples (A, B, and C), contributing a reproducible filtering and quarantine pipeline for security research on real prompts.

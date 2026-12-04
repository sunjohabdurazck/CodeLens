"""Build the sample C confirmatory set: drop anything overlapping samples A and B (users, prompts, code)."""
import hashlib
import json
from pathlib import Path

import pandas as pd

from codelens.data.dedup import cluster_near_duplicates, normalise_code, normalise_text


def overlap_mask(prior, new, normaliser, threshold=0.8):
    texts = list(prior) + list(new)
    clusters = cluster_near_duplicates(texts, threshold=threshold, normaliser=normaliser)
    n = len(prior)
    return [clusters[n + i] < n for i in range(len(new))]


def main():
    prior = pd.concat(
        [pd.read_csv("data/processed/dataset.csv"), pd.read_csv("data/processed_b/dataset.csv")],
        ignore_index=True,
    )
    c = pd.read_csv("data/processed_c/dataset.csv")
    rows_before = len(c)
    c = c[~c.user_hash.isin(set(prior.user_hash))].reset_index(drop=True)
    after_user = len(c)
    dup_prompt = overlap_mask(prior.prompt, c.prompt, normalise_text)
    dup_code = overlap_mask(prior.code, c.code, normalise_code)
    drop = [p or q for p, q in zip(dup_prompt, dup_code)]
    c = c[[not d for d in drop]].reset_index(drop=True)
    out = Path("data/processed_c/confirmatory.csv")
    c.to_csv(out, index=False)
    sets = [set(json.loads(s)) for s in c.bandit_tests]
    manifest = {
        "rows_before": rows_before,
        "after_user_filter": after_user,
        "dropped_prompt_dups": int(sum(dup_prompt)),
        "dropped_code_dups": int(sum(dup_code)),
        "final_rows": len(c),
        "any_finding_positives": sum(len(s) > 0 for s in sets),
        "groups": int(c.group.nunique()),
        "sha256": hashlib.sha256(out.read_bytes()).hexdigest(),
    }
    Path("data/processed_c/confirmatory_c_manifest.json").write_text(json.dumps(manifest, indent=2))
    print(manifest)


if __name__ == "__main__":
    main()

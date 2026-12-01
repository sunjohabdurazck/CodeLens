"""Raw WildChat JSONL (HF row format) -> processed dataset with quarantine, labels, groups and splits.

Order matters (fixes the original): extract -> secret scan/quarantine -> measure -> group -> split.
Nothing unscrubbed is written to disk except the quarantine COUNTS. Python-only here; other languages are
counted in the funnel and dropped from the labelled set (no analyzer), not silently treated as zero.
"""
import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import pandas as pd
from codelens.data.extract import iter_pairs
from codelens.data.split import split_records

from codelens.labeling.quality import measure_python
from codelens.security.secrets import process_record


def conversations(path):
    for line in open(path, encoding="utf-8"):
        if not line.strip():
            continue
        r = json.loads(line)
        turns = r.get("conversation", [])
        if r.get("toxic") or any(t.get("toxic") for t in turns):
            continue                                    # exclude flagged toxic content
        ip = next((t.get("hashed_ip") for t in turns if t.get("hashed_ip")), None)
        yield {"id": r.get("conversation_hash"), "model": r.get("model"), "user_hash": ip,
               "turns": [{"role": t["role"], "text": t.get("content", "")} for t in turns if t.get("role") in ("user", "assistant")]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=13); ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    funnel, qcount = Counter(), Counter()
    rows = []
    for k, pair in enumerate(iter_pairs(conversations(a.raw))):
        funnel["pairs_extracted"] += 1
        if pair.context_dependent: funnel["dropped_context_dependent"] += 1; continue
        if pair.language != "python": funnel[f"dropped_lang_{'unknown' if pair.language == 'unknown' else 'non_python'}"] += 1; continue
        v = process_record(pair.prompt, pair.code)
        if v.quarantined:
            funnel["quarantined_secret"] += 1
            for f in (*v.prompt_findings, *v.code_findings): qcount[f.kind] += 1   # counts only, never values
            continue
        m = measure_python(v.code_clean)
        if not m["label_valid"]: funnel["dropped_tool_failure"] += 1; continue
        if not m["dimensions"].get("parses", False): funnel["dropped_syntax_error"] += 1; continue
        rows.append({**pair.__dict__, "prompt": v.prompt_clean, "code": v.code_clean, **m["dimensions"]})
        funnel["kept"] += 1
        if a.limit and funnel["kept"] >= a.limit: break
    recs = [{k: r[k] for k in ("prompt", "code", "conversation_id", "turn_index", "user_hash")} for r in rows]
    fractions = {"train": 0.70, "val": 0.15, "test": 0.15}
    ids, groups, splits, manifest = split_records(recs, fractions, seed=a.seed)
    df = pd.DataFrame(rows)
    df["record_id"], df["group"], df["split"] = ids, groups, splits
    for c in ("pylint_symbols", "bandit_tests"): df[c] = df[c].apply(json.dumps)
    df.to_csv(out / "dataset.csv", index=False)
    manifest["dataset_sha256"] = hashlib.sha256((out / "dataset.csv").read_bytes()).hexdigest()
    (out / "split_manifest.json").write_text(json.dumps(manifest, indent=2))
    (out / "funnel.json").write_text(json.dumps({"funnel": funnel, "quarantine_by_kind": qcount}, indent=2))
    print(json.dumps({"funnel": funnel, "splits": manifest["splits"]}, indent=2))

if __name__ == "__main__":
    main()

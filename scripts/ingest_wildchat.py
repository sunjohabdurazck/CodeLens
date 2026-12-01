"""Seeded RANDOM sample of WildChat-1M to JSONL (the original took the first N streamed rows).
Requires accepting the dataset terms on Hugging Face. Raw output stays in data/raw (gitignored). Record the HF revision."""
import argparse
import json

from datasets import load_dataset

ap = argparse.ArgumentParser(); ap.add_argument("--n", type=int, default=20000); ap.add_argument("--seed", type=int, default=13)
ap.add_argument("--out", default="data/raw/wildchat.jsonl"); a = ap.parse_args()
ds = load_dataset("allenai/WildChat-1M", split="train").shuffle(seed=a.seed).select(range(a.n))
with open(a.out, "w", encoding="utf-8") as f:
    f.writelines(json.dumps(r, default=str, ensure_ascii=False) + "\n" for r in ds)
print("revision/info:", ds.info.version, ds.info.download_checksums and "checksums recorded" or "")

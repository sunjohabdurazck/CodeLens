#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
while kill -0 "$(cat ingest_c.pid)" 2>/dev/null; do sleep 30; done
grep -q "revision/info" ingest_c.log || { echo "ingest did not finish cleanly; see ingest_c.log"; exit 1; }
python scripts/dedupe_new.py --raw data/raw/wildchat_c.jsonl \
  --exclude data/raw/wildchat.jsonl data/raw/wildchat_b_new.jsonl --out data/raw/wildchat_c_new.jsonl
python scripts/build_dataset.py --raw data/raw/wildchat_c_new.jsonl --out data/processed_c
echo "sample C build finished"

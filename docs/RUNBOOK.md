# Runbook (commands to run on YOUR machine; nothing here was executed with real data)
```bash
python -m venv .venv && source .venv/bin/activate && pip install -e ".[dev,ml]"
pre-commit install && make test                       # 50+ unit tests, no GPU needed
make sandbox                                           # builds the Docker sandbox image
# 1. ingest (random seeded sample; keep raw data OUTSIDE git)  -> see scripts/ingest_wildchat.py
# 2. extract -> scan/quarantine -> measure -> split
python scripts/build_dataset.py --raw data/raw/wildchat.jsonl --out data/processed --seed 13
# 3. baselines + trivial baselines (CPU)
python scripts/run_baselines.py --data data/processed/dataset.csv --out results/preds
# 4. neural models, 5 seeds each (GPU recommended)
for m in M2 M3 M4 M5 M7; do python -m codelens.training.train_text --config configs/experiment.yaml \
   --data data/processed/dataset.csv --model $m --seeds 11 22 33 44 55 --out results/preds/$m; done
# 5. evaluate once, after tagging prereg-v1
python scripts/evaluate.py --preds results/preds --out results/tables --ledger results/ledger.jsonl
python -m codelens.evaluation.ledger results/ledger.jsonl   # exits non-zero on drift
```
Smoke test before a long run: set `epochs: 1`, `seeds: [11]`, 200 rows. Use `torch.save` only for state_dicts and load with `weights_only=True`.

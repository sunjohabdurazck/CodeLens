# Reproducing the legacy numbers (do this once, then freeze them under `legacy/`)
1. From the ORIGINAL repo with the original `data/processed/{test.csv}` and `results/metrics/predictions.json`:
   `python -m src.eval.ablation --test data/processed/test.csv --predictions results/metrics/predictions.json`
2. Diff against `results/tables/ablation.csv`. Any mismatch → the table was edited or stale; do not cite it.
3. Add the missing rows with the legacy code: train-mean and train-median predictors on `train.csv`.
4. Record `sha256sum` of test.csv/predictions.json and the git commit in `legacy/README.md`.

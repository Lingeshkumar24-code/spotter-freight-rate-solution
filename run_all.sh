#!/usr/bin/env bash
# Runs the complete pipeline from the project root.
set -e
python src/train_validate.py   # time-based validation + model comparison
python src/predict.py          # final model -> validation_predictions.csv + December predictions
python src/eda.py              # data-quality summary + figures
python score.py --predictions validation_predictions.csv --december-predictions outputs/december_predictions.csv


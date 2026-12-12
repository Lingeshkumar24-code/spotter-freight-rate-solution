# Freight rate prediction

This project predicts the posted price of a truckload in US dollars. It learns from 48,000 labeled loads from January through October 2025 and predicts rates for 12,000 unlabeled loads from November and December 2025.

**Result:** The robust log-linear model had the lowest average backtest MAE, **$121.22**. Its MAE on the separate September–October holdout was **$167.20**. Neither number is Spotter’s score on its withheld November–December labels.

[PDF report](results/Freight_Rate_Report.pdf) · [12,000 load predictions](results/validation_predictions.csv) · [December predictions](results/december_predictions.csv) · [All published figures](results/figures)

## 1. Data and quality checks

The training target is `posted_rate`. Model inputs include distance, equipment type, weight, market index, quote signal, and day of week. `load_id` is used to match predictions to the template, not as a model feature.

- **Weight:** 292 training weights were negative and 300 were missing. Negative values were treated as sign errors by taking the absolute value. Missing weights were filled using medians by equipment type, with a fallback median when needed.
- **Market index:** 374 training values were missing. These were filled using the median from the current training split.
- **Unusual posted rates:** The full-data fit flagged 677 training labels (1.41%) as unusually far from the model’s estimate. These are suspected label issues, not confirmed errors. No holdout rows were removed from scoring.

![Two histograms of training dollars per mile, before and after excluding suspected training-label outliers](results/figures/01_rate_per_mile.png)

The histogram shows how excluding the flagged training labels changes the distribution of dollars per mile. The count axis is logarithmic so the tails are visible.

![Monthly median rate per mile for labeled loads alongside the monthly mean market index](results/figures/03_monthly_trend.png)

The market-index line extends into November and December using unlabeled inputs. The dollars-per-mile line stops in October because actual rates for the final prediction period were not supplied.

![Average market index by day of the week](results/figures/04_weekday_pattern.png)

The average market index changes through the week. The stronger models include day-of-week features so they can represent those recurring differences. See the [data quality summary](results/data_quality_summary.json) for the full counts.

## 2. Modeling and validation

Three models were compared: an equipment baseline, a robust additive regression in dollars, and a robust log-linear regression. The baseline uses distance and equipment. The stronger models add weight, market index, quote signal, weekday, and interactions such as distance × equipment and distance × market index.

The selected model predicts the log of the rate and converts it back to dollars. The fitting procedure first downweights large residuals, then flags training labels more than **0.30 log units** away from the robust estimate and refits without them. Medians, weights, and flags are recalculated inside each training split. The model does not use labels from the period it is predicting.

| Step | Train on | Evaluate or predict |
| --- | --- | --- |
| Pick a model | Earlier months, expanding each fold | One month at a time: May, June, July, August |
| Measure the selected model on a separate holdout | January–August | All September–October rows |
| Refit for submission | January–October | All 12,000 November–December loads |

### Model comparison

| Model | Mean backtest MAE | Mean backtest MAPE |
| --- | ---: | ---: |
| Equipment baseline | $165.85 | 7.45% |
| Robust additive | $121.85 | 5.43% |
| **Robust log-linear** | **$121.22** | **5.31%** |

MAE is the average absolute error in dollars. MAPE is the average absolute percentage error. The log-linear model won by only **$0.63 MAE** over the additive model, so the two were close.

![Horizontal bars comparing mean backtest MAE, with robust log-linear lowest](results/figures/06_model_comparison.png)

On the untouched September–October holdout, the selected model recorded **$167.20 MAE**, **$652.04 RMSE**, **7.21% MAPE**, and **0.817 R²**. RMSE gives more weight to large errors.

[Per-fold results](results/backtest_by_fold.csv) · [Backtest averages](results/backtest_summary.csv) · [Holdout metrics](results/holdout_sep_oct.csv)

## 3. December scenario

The fixed scenario is **Lexington → Fort Wayne, 360 miles, Dry Van, 32,000 lb**. Those shipment details stay constant. Since the template does not provide a daily market index or quote signal, the code approximates them using same-day averages from the unlabeled loads. That makes this a batch prediction: it assumes those features are available for the day being scored, and it does not use actual rates. The chart estimates a market-level pattern, not lane-specific conditions.

![Scorer-generated line chart of the 31 predicted daily December rates for the fixed shipment](results/figures/candidate_december.png)

The 31 predicted rates range from **$814.32 to $834.41**. The supplied scorer checks file structure and produces the chart; it does not report final prediction accuracy. The [December CSV in this repo](results/december_predictions.csv) is a compact date-and-rate copy. Running the pipeline generates the full scorer-ready version.

## 4. Reproduce the results

Use **Python 3.13**. The reference run used NumPy 2.2.3, pandas 2.2.3, and Matplotlib 3.10.1.

1. Clone or download this repository and open a terminal in its root folder.
2. Put the original `score.py` from the Spotter starter kit in the root. Create a `data/` folder and put these four original files in it: `train_test.csv`, `validation.csv`, `validation_predictions_template.csv`, and `december_chart_inputs.csv`.
   If the downloaded filenames contain hyphens, rename them locally before running: `train-test.csv` → `train_test.csv`, `validation-predictions-template.csv` → `validation_predictions_template.csv`, and `december-chart-inputs.csv` → `december_chart_inputs.csv`. Leave `validation.csv` unchanged.
3. Run these commands in order (PowerShell, Command Prompt, or Bash):

```text
python -m pip install -r requirements.txt
python src/train_validate.py
python src/predict.py
python src/eda.py
python score.py --predictions validation_predictions.csv --december-predictions outputs/december_predictions.csv
```

On a Bash shell, `bash run_all.sh` runs the four project commands after dependencies are installed. The sequence is important: prediction reads the model choice written by validation, and the graph script reads diagnostics written by prediction.

| File or folder | What it contains |
| --- | --- |
| `src/features.py` | Reads the original input files and parses dates |
| `src/train_validate.py` | Fits the three models, runs the time splits, and saves the chosen model name |
| `src/predict.py` | Refits that model and writes both prediction CSVs |
| `src/eda.py` | Produces the data quality summary and diagnostic figures |
| `validation_predictions.csv` | Reproduced final file: exactly `load_id,predicted_rate`, with one positive finite prediction per template ID |
| `outputs/december_predictions.csv` | Reproduced 31-row scorer input; the original December template stays unchanged |
| `scorer_results/candidate_december.png` | Chart generated by the supplied scorer |
| `results/` | Saved PDF, five graphs, prediction CSVs, and aggregate evaluation outputs |

The original datasets, starter files, and row-level actual rates are not in this repository. The starter kit is needed to rerun the training, but the links above let you inspect the report and saved results without rerunning it.

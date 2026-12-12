"""Refit the selected model and fill both Spotter output templates."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from features import load_data
from train_validate import FreightModel


def main():
    train, valid = load_data()
    choice = json.loads(Path("outputs/model_choice.json").read_text())
    model = FreightModel(choice["model"]).fit(train)
    train[["load_id"]].assign(bad_label=model.bad_label, log_resid=model.log_residual).to_csv(
        "outputs/label_outlier_flags.csv", index=False
    )
    predictions = valid[["load_id"]].assign(predicted_rate=model.predict(valid).round(2))
    template = pd.read_csv("data/validation_predictions_template.csv")
    result = template[["load_id"]].merge(predictions, on="load_id", how="left", validate="one_to_one")
    if len(result) != len(template) or not np.isfinite(result.predicted_rate).all():
        raise ValueError("Each template load must have a finite prediction.")
    result.to_csv("validation_predictions.csv", index=False)

    december = pd.read_csv("data/december_chart_inputs.csv", parse_dates=["date"])
    # Estimate market conditions for each day with the unlabeled loads.
    daily = valid.groupby("date")[["market_index", "quote_signal"]].mean()
    chart_features = december.join(daily, on="date")
    if chart_features[["market_index", "quote_signal"]].isna().any().any():
        raise ValueError("Market features are missing for a December chart date.")
    december["predicted_rate"] = model.predict(chart_features).round(2)
    december.to_csv("outputs/december_predictions.csv", index=False)


if __name__ == "__main__":
    main()

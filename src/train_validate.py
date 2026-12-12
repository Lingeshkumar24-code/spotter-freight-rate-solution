"""Fold-local robust regression for posted freight rates."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from features import load_data

MODELS = ("Equipment baseline", "Robust additive", "Robust log-linear")
THRESHOLD = 0.30


def fit_coefficients(features, target, weights):
    """Solve weighted least squares with a small ridge penalty."""
    weighted_features = features * weights[:, None]
    penalty = 0.05 * np.eye(features.shape[1])
    penalty[0, 0] = 0  # Leave the intercept alone.
    return np.linalg.solve(
        features.T @ weighted_features + penalty,
        features.T @ (weights * target),
    )


class FreightModel:
    def __init__(self, name):
        self.name = name
        self.log_target = name == "Robust log-linear"

    def design(self, loads):
        distance = loads.distance.to_numpy() / 1000
        distance_term = np.log(distance) if self.log_target else distance
        flatbed = loads.equipment.eq("Flatbed").to_numpy(dtype=float)
        reefer = loads.equipment.eq("Reefer").to_numpy(dtype=float)

        columns = [
            np.ones(len(loads)), distance_term, flatbed, reefer,
            distance * flatbed, distance * reefer,
        ]
        if self.name == "Equipment baseline":
            return np.column_stack(columns)

        weight = loads.weight.abs()
        weight = weight.fillna(loads.equipment.map(self.weight_median))
        weight = weight.fillna(self.weight_median.median()).to_numpy() / 40000
        market = loads.market_index.fillna(self.market_median).to_numpy() - 1
        quote = loads.quote_signal.to_numpy()
        columns += [
            weight, distance * weight, market, market * distance,
            quote, quote * distance, np.log1p(distance), distance ** 2,
            weight * flatbed, weight * reefer,
            market * distance * flatbed, market * distance * reefer,
        ]
        weekday = loads.date.dt.dayofweek
        for day in range(1, 7):  # Monday is the reference weekday.
            columns.append(weekday.eq(day).to_numpy(dtype=float))
        return np.column_stack(columns)

    def fit(self, train):
        self.weight_median = train.weight.abs().groupby(train.equipment).median()
        self.market_median = train.market_index.median()
        features = self.design(train)
        rates = train.posted_rate.to_numpy()
        if self.log_target:
            target = np.log(rates)
            distance_weights = np.ones(len(train))
        else:
            target = rates
            miles_in_thousands = train.distance.to_numpy() / 1000
            distance_weights = 1 / (0.4 + miles_in_thousands) ** 2

        # Gradually reduce the influence of large errors before flagging them.
        robust_weights = np.ones(len(train))
        for _ in range(8):
            weights = distance_weights * robust_weights
            self.coef = fit_coefficients(features, target, weights)
            predicted = self.rates_from_features(features)
            residual = np.log(rates / predicted)
            robust_weights = np.minimum(1, 0.06 / np.maximum(np.abs(residual), 1e-8))

        self.log_residual = residual
        self.bad_label = np.abs(residual) > THRESHOLD
        weights = distance_weights * ~self.bad_label
        self.coef = fit_coefficients(features, target, weights)
        return self

    def rates_from_features(self, features):
        rates = features @ self.coef
        if self.log_target:
            rates = np.exp(rates)
        return np.maximum(rates, 1.0)

    def predict(self, loads):
        return self.rates_from_features(self.design(loads))


def metrics(actual, predicted):
    errors = actual - predicted
    return {"raw_MAE": np.abs(errors).mean(),
            "raw_RMSE": np.sqrt(np.mean(errors ** 2)),
            "raw_MAPE_%": np.mean(np.abs(errors / actual)) * 100,
            "raw_MdAPE_%": np.median(np.abs(errors / actual)) * 100,
            "raw_R2": 1 - np.sum(errors ** 2) / np.sum((actual - actual.mean()) ** 2)}


def main():
    Path("outputs").mkdir(exist_ok=True)
    train, _ = load_data()
    month = train.date.dt.month
    folds = []
    for test_month in (5, 6, 7, 8):
        fit = train[month < test_month]
        test = train[month == test_month]
        for name in MODELS:
            model = FreightModel(name).fit(fit)
            folds.append({"model": name, "test_month": test_month,
                          **metrics(test.posted_rate.to_numpy(), model.predict(test))})
    folds = pd.DataFrame(folds)
    summary = folds.groupby("model").mean(numeric_only=True).drop(columns="test_month")
    chosen = summary.raw_MAE.idxmin()
    folds.to_csv("outputs/backtest_by_fold.csv", index=False)
    summary.to_csv("outputs/backtest_summary.csv")
    fit = train[month <= 8]
    test = train[month >= 9]
    model = FreightModel(chosen).fit(fit)
    predictions = model.predict(test)
    holdout = {"model": chosen, **metrics(test.posted_rate.to_numpy(), predictions)}
    pd.DataFrame([holdout]).to_csv("outputs/holdout_sep_oct.csv", index=False)
    test[["load_id", "date", "posted_rate", "distance", "equipment"]].assign(
        pred_best=predictions
    ).to_csv("outputs/holdout_predictions.csv", index=False)
    Path("outputs/model_choice.json").write_text(json.dumps({"model": chosen}))
    print(summary.round(3).to_string())
    print("Untouched September-October holdout:", holdout)


if __name__ == "__main__":
    main()

"""Exploratory data analysis: prints a data-quality summary and saves figures to figures/."""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from features import load_data

plt.rcParams.update({"figure.dpi": 130, "axes.spines.top": False, "axes.spines.right": False})
TEAL = "#064A56"


def main():
    Path("figures").mkdir(exist_ok=True)
    train, valid = load_data("data")
    train["rpm"] = train["posted_rate"] / train["distance"]
    flags = pd.read_csv("outputs/label_outlier_flags.csv")
    train["bad_label"] = train["load_id"].map(flags.set_index("load_id")["bad_label"])

    # ---------------- data-quality summary ----------------
    summary = {
        "train_rows": len(train), "validation_rows": len(valid),
        "train_dates": [str(train.date.min()), str(train.date.max())],
        "validation_dates": [str(valid.date.min()), str(valid.date.max())],
        "duplicate_rows": int(train.drop(columns="load_id").duplicated().sum()),
        "missing_weight_train": int(train.weight.isna().sum()),
        "missing_weight_valid": int(valid.weight.isna().sum()),
        "missing_market_index_train": int(train.market_index.isna().sum()),
        "missing_market_index_valid": int(valid.market_index.isna().sum()),
        "negative_weight_train": int((train.weight < 0).sum()),
        "negative_weight_valid": int((valid.weight < 0).sum()),
        "weight_capped_at_47500_train": int((train.weight.abs() == 47500).sum()),
        "suspected_label_outliers": int(train.bad_label.sum()),
        "suspected_label_outliers_pct": round(float(train.bad_label.mean() * 100), 2),
        "suspected_too_low": int((train.bad_label & (flags.log_resid < 0)).sum()),
        "suspected_too_high": int((train.bad_label & (flags.log_resid > 0)).sum()),
    }
    json.dump(summary, open("outputs/data_quality_summary.json", "w"), indent=2)
    print(json.dumps(summary, indent=2))

    # 1) rate per mile histogram -> shows the corrupted labels
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.6))
    ax[0].hist(train.rpm.clip(upper=15), bins=120, color=TEAL)
    ax[0].set_yscale("log")
    ax[0].set(title="Rate per mile (log count): tails include suspected outliers", xlabel="$ / mile", ylabel="rows")
    ok = train[~train.bad_label]
    ax[1].hist(ok.rpm, bins=100, color=TEAL)
    ax[1].set(title="After removing flagged rows", xlabel="$ / mile")
    fig.tight_layout()
    fig.savefig("figures/01_rate_per_mile.png")
    plt.close(fig)

    # 2) rate vs distance by equipment
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    for eq, col in zip(["Dry Van", "Flatbed", "Reefer"], [TEAL, "#E08A1E", "#C0392B"]):
        s = ok[ok.equipment == eq].sample(1500, random_state=1)
        ax.scatter(s.distance, s.posted_rate, s=5, alpha=0.5, label=eq, color=col)
    ax.set(title="Rate vs distance (clean rows)", xlabel="distance (miles)", ylabel="posted rate ($)")
    ax.legend(markerscale=3)
    fig.tight_layout()
    fig.savefig("figures/02_rate_vs_distance.png")
    plt.close(fig)

    # 3) monthly trend of market index and rate per mile
    m = ok.assign(month=ok.date.dt.to_period("M").astype(str)).groupby("month").agg(
        rpm=("rpm", "median"), mi=("market_index", "mean"))
    vm = valid.assign(month=valid.date.dt.to_period("M").astype(str)).groupby("month").market_index.mean()
    fig, ax = plt.subplots(figsize=(7, 3.8))
    ax.plot(m.index, m.rpm, "o-", color=TEAL, label="median $/mile (train)")
    ax.set_ylabel("median $/mile")
    ax2 = ax.twinx()
    ax2.plot(list(m.index) + list(vm.index), list(m.mi) + list(vm.values), "s--", color="#E08A1E", label="mean market_index")
    ax2.set_ylabel("market_index")
    ax2.spines["right"].set_visible(True)
    ax.set_title("Monthly $/mile and market_index (Nov-Dec = validation features)")
    ax.tick_params(axis="x", rotation=45)
    fig.tight_layout()
    fig.savefig("figures/03_monthly_trend.png")
    plt.close(fig)

    # 4) weekly pattern in market_index
    dow = train.assign(dow=train.date.dt.dayofweek).groupby("dow").market_index.mean()
    fig, ax = plt.subplots(figsize=(5, 3.2))
    ax.bar(["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"], dow.values, color=TEAL)
    ax.set(title="Average market_index by weekday", ylim=(0.9, 1.2))
    fig.tight_layout()
    fig.savefig("figures/04_weekday_pattern.png")
    plt.close(fig)

    # 5) hold-out actual vs predicted (if available)
    try:
        h = pd.read_csv("outputs/holdout_predictions.csv")
        c = h
        fig, ax = plt.subplots(figsize=(4.8, 4.5))
        ax.scatter(c.posted_rate, c.pred_best, s=3, alpha=0.3, color=TEAL)
        lim = [0, c.posted_rate.max()]
        ax.plot(lim, lim, "r--", lw=1)
        ax.set(title="Hold-out Sep-Oct: actual vs predicted", xlabel="actual ($)", ylabel="predicted ($)")
        fig.tight_layout()
        fig.savefig("figures/05_holdout_actual_vs_pred.png")
        plt.close(fig)
    except FileNotFoundError:
        pass

    # 6) model comparison on the hold-out
    try:
        r = pd.read_csv("outputs/backtest_summary.csv").sort_values("raw_MAE", ascending=False)
        fig, ax = plt.subplots(figsize=(7, 3.4))
        ax.barh(r.model, r.raw_MAE, color=TEAL)
        ax.set(title="Mean backtest MAE on all rows ($, lower is better)")
        fig.tight_layout()
        fig.savefig("figures/06_model_comparison.png")
        plt.close(fig)
    except FileNotFoundError:
        pass


if __name__ == "__main__":
    main()



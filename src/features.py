"""Load the two datasets supplied by Spotter."""
import pandas as pd


def load_data(data_dir="data"):
    train = pd.read_csv(f"{data_dir}/train_test.csv", parse_dates=["date"])
    valid = pd.read_csv(f"{data_dir}/validation.csv", parse_dates=["date"])
    return train, valid

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
FEATURES_PATH = ROOT / "data" / "processed" / "hour_features.csv"

TARGET = "cnt"
TEST_START = "2012-07-01"   # sve od ovog trenutka (uključujući) je test skup


def load_features(path=FEATURES_PATH):
    """Učitava tabelu obeležja pripremljenu u notebook-u 02 (indeks = vreme)."""
    return pd.read_csv(path, index_col="ts", parse_dates=True)


def split_train_test(data, test_start=TEST_START):
    """Vremenska podela: sve pre test_start je trening, sve od test_start je test."""
    train = data.loc[data.index < test_start]
    test = data.loc[data.index >= test_start]
    return train, test


def regression_metrics(y_true, y_pred):
    """MAE, RMSE i R2 za jedan skup predikcija."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    err = y_true - y_pred
    mae = np.mean(np.abs(err))
    rmse = np.sqrt(np.mean(err ** 2))
    r2 = 1 - np.sum(err ** 2) / np.sum((y_true - y_true.mean()) ** 2)
    return {"MAE": mae, "RMSE": rmse, "R2": r2}
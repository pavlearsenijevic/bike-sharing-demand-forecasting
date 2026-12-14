import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import TimeSeriesSplit

ROOT = Path(__file__).resolve().parents[1]
FEATURES_PATH = ROOT / "data" / "processed" / "hour_features.csv"
RESULTS_PATH = ROOT / "results" / "models.csv"
PARAMS_PATH = ROOT / "results" / "hyperparameters.json"

TARGET = "cnt"
TEST_START = "2012-07-01"   # sve od ovog trenutka (uključujući) je test skup
RANDOM_STATE = 42

# Grupe obeležja: stabla koriste sirova kalendarska obeležja, MLP ciklična
CYCLIC_FEATURES = ["hr_sin", "hr_cos", "mnth_sin", "mnth_cos", "weekday_sin", "weekday_cos"]
RAW_CALENDAR = ["hr", "mnth", "weekday"]


def load_features(path=FEATURES_PATH):
    """Učitava tabelu obeležja pripremljenu u notebook-u 02 (indeks = vreme)."""
    return pd.read_csv(path, index_col="ts", parse_dates=True)


def split_train_test(data, test_start=TEST_START):
    """Vremenska podela: sve pre test_start je trening, sve od test_start je test."""
    train = data.loc[data.index < test_start]
    test = data.loc[data.index >= test_start]
    return train, test


def feature_sets(data):
    """Vraća (obeležja za stabla, obeležja za MLP)."""
    svi = [c for c in data.columns if c != TARGET]
    stabla = [c for c in svi if c not in CYCLIC_FEATURES]
    mlp = [c for c in svi if c not in RAW_CALENDAR]
    return stabla, mlp


def make_cv(n_splits=4, test_size=1500):
    """Vremenska unakrsna validacija (rastući prozor), ista za sve modele."""
    return TimeSeriesSplit(n_splits=n_splits, test_size=test_size)


def regression_metrics(y_true, y_pred):
    """MAE, RMSE i R2 za jedan skup predikcija."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    err = y_true - y_pred
    mae = np.mean(np.abs(err))
    rmse = np.sqrt(np.mean(err ** 2))
    r2 = 1 - np.sum(err ** 2) / np.sum((y_true - y_true.mean()) ** 2)
    return {"MAE": mae, "RMSE": rmse, "R2": r2}


def evaluation_row(y_true, y_pred, workday_mask):
    """Ukupne metrike, relativni MAE, srednja greška i greške po tipu dana."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    radni = np.asarray(workday_mask, dtype=bool)
    err = y_true - y_pred
    row = regression_metrics(y_true, y_pred)
    row.update({
        "MAE_%_proseka": 100 * np.abs(err).mean() / y_true.mean(),
        "ME": err.mean(),
        "MAE_radni": np.abs(err[radni]).mean(),
        "MAE_neradni": np.abs(err[~radni]).mean(),
        "RMSE_radni": np.sqrt((err[radni] ** 2).mean()),
        "RMSE_neradni": np.sqrt((err[~radni] ** 2).mean()),
    })
    return row


def save_result(name, row, path=RESULTS_PATH):
    """Upisuje (ili zamenjuje) red sa rezultatima modela u results/models.csv."""
    path.parent.mkdir(exist_ok=True)
    novi = pd.DataFrame([row], index=pd.Index([name], name="Model"))
    if path.exists():
        stari = pd.read_csv(path, index_col="Model").drop(index=name, errors="ignore")
        novi = pd.concat([stari, novi])
    novi.round(3).to_csv(path)


def save_params(name, params, path=PARAMS_PATH):
    """Čuva izabrane hiperparametre modela u results/hyperparameters.json."""
    path.parent.mkdir(exist_ok=True)
    sve = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    sve[name] = {k: (v.item() if hasattr(v, "item") else v) for k, v in params.items()}
    path.write_text(json.dumps(sve, indent=2, ensure_ascii=False), encoding="utf-8")
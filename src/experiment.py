import json

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.common import PARAMS_PATH, RANDOM_STATE


# ---------------------------------------------------------------- obeležja
def build_feature_table(raw, fill_short_gaps=True, max_short_gap=2):
    """Gradi tabelu obeležja istim postupkom kao notebook 02.

    fill_short_gaps=True  -> kratke rupe (do 2 sata) popunjene nulom (glavna varijanta)
    fill_short_gaps=False -> bez popunjavanja (varijanta za proveru osetljivosti)
    """
    df = raw.copy()
    df['dteday'] = pd.to_datetime(df['dteday'])
    df['ts'] = df['dteday'] + pd.to_timedelta(df['hr'], unit='h')

    full_idx = pd.date_range(df['ts'].min(), df['ts'].max(), freq='h')
    cnt_grid = df.set_index('ts')['cnt'].reindex(full_idx)
    is_gap = cnt_grid.isna()
    gap_id = (is_gap != is_gap.shift()).cumsum()
    gap_len = is_gap.groupby(gap_id).transform('sum')

    cnt_filled = cnt_grid.copy()
    if fill_short_gaps:
        cnt_filled[is_gap & (gap_len <= max_short_gap)] = 0

    data = df.set_index('ts').copy()
    data.loc[data['hum'] == 0, 'hum'] = np.nan
    data['hum'] = data['hum'].interpolate(method='time')
    data['weathersit'] = data['weathersit'].replace(4, 3)

    for naziv, kolona, period, pomeraj in [('hr', 'hr', 24, 0), ('mnth', 'mnth', 12, 1), ('weekday', 'weekday', 7, 0)]:
        ugao = 2 * np.pi * (data[kolona] - pomeraj) / period
        data[f'{naziv}_sin'] = np.sin(ugao)
        data[f'{naziv}_cos'] = np.cos(ugao)

    lag_df = pd.DataFrame({f'lag_{k}': cnt_filled.shift(k) for k in [1, 2, 3, 24, 168]})
    past = cnt_filled.shift(1)
    roll_df = pd.DataFrame({
        'roll_mean_3':   past.rolling(3,   min_periods=2).mean(),
        'roll_mean_24':  past.rolling(24,  min_periods=18).mean(),
        'roll_mean_168': past.rolling(168, min_periods=126).mean(),
        'roll_std_24':   past.rolling(24,  min_periods=18).std(),
    })
    same_hour = pd.concat([cnt_filled.shift(24 * k) for k in range(1, 8)], axis=1)
    seasonal_df = pd.DataFrame({
        'same_hour_mean_7d': same_hour.mean(axis=1).where(same_hour.notna().sum(axis=1) >= 5)
    })

    data = data.join(pd.concat([lag_df, roll_df, seasonal_df], axis=1))
    data = data.drop(columns=['instant', 'dteday', 'casual', 'registered', 'yr', 'season', 'atemp'])
    return data.dropna()


# ------------------------------------------------------------------ modeli
def load_params(name, path=PARAMS_PATH):
    """Čita izabrane hiperparametre modela iz results/hyperparameters.json."""
    return json.loads(path.read_text(encoding="utf-8"))[name]


def build_model(name, params, seed=RANDOM_STATE):
    """Pravi model sa izabranim hiperparametrima i zadatim seed-om."""
    if name == 'Random Forest':
        return RandomForestRegressor(random_state=seed, n_jobs=-1, **params)
    if name == 'XGBoost':
        from xgboost import XGBRegressor
        return XGBRegressor(objective='reg:squarederror', tree_method='hist',
                            random_state=seed, n_jobs=-1, **params)
    if name == 'MLP':
        pipe = Pipeline([('scaler', StandardScaler()),
                         ('mlp', MLPRegressor(max_iter=300, random_state=seed))])
        p = {k: (tuple(v) if isinstance(v, list) else v) for k, v in params.items()}
        return pipe.set_params(**p)
    raise ValueError(f"Nepoznat model: {name}")


# -------------------------------------------------- važnost obeležja (grupe)
def feature_groups(features):
    """Razvrstava obeležja u grupe (kalendar, vreme, istorija potražnje)."""
    kalendar_imena = {'hr', 'mnth', 'weekday', 'holiday', 'workingday'}

    def grupa(c):
        if c in kalendar_imena or c.endswith(('_sin', '_cos')):
            return 'Kalendar'
        if c in {'temp', 'hum', 'windspeed', 'weathersit'}:
            return 'Vreme'
        if c.startswith('lag_'):
            return 'Pomeraji (lag)'
        if c.startswith('roll_'):
            return 'Pokretni proseci'
        if c == 'same_hour_mean_7d':
            return 'Sezonski prosek'
        raise ValueError(f"Obeležje bez grupe: {c}")

    grupe = {}
    for c in features:
        grupe.setdefault(grupa(c), []).append(c)
    istorija = [c for g in ('Pomeraji (lag)', 'Pokretni proseci', 'Sezonski prosek') for c in grupe.get(g, [])]
    grupe['Istorija potražnje (ukupno)'] = istorija
    return grupe


def grouped_permutation_importance(model, X, y, groups, n_repeats=5, seed=RANDOM_STATE):
    """Porast MAE kada se vrednosti cele grupe obeležja zajedno nasumično pomešaju."""
    rng = np.random.default_rng(seed)
    osnovna = mean_absolute_error(y, model.predict(X))
    rows = []
    for naziv, kolone in groups.items():
        porast = []
        for _ in range(n_repeats):
            Xp = X.copy()
            perm = rng.permutation(len(X))
            Xp[kolone] = X[kolone].to_numpy()[perm]      # ista permutacija za sve kolone grupe
            porast.append(mean_absolute_error(y, model.predict(Xp)) - osnovna)
        rows.append({'Grupa': naziv, 'Porast_MAE': np.mean(porast), 'Std': np.std(porast)})
    return pd.DataFrame(rows).set_index('Grupa'), osnovna
"""Аномалии на уровне «аэропорт вылета × день»: IQR и IsolationForest, обучаются только на train."""

from typing import Literal

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

PANEL_FEATS = ["n_flights", "avg_arr", "w_sum", "c_sum", "tavg", "prcp", "snow", "wspd"]


def airport_day_panel(flights: pd.DataFrame, weather: pd.DataFrame) -> pd.DataFrame:
    g = flights.assign(airport_id=flights["Dep_Airport"].astype(str), time=flights["FlightDate"])
    panel = g.groupby(["airport_id", "time"]).agg(
        n_flights=("late", "size"), avg_arr=("Arr_Delay", "mean"),
        w_sum=("Delay_Weather", "sum"), c_sum=("Delay_Carrier", "sum"))
    w = weather.assign(airport_id=weather["airport_id"].astype(str)).set_index(["airport_id", "time"])
    return panel.join(w[["tavg", "prcp", "snow", "wspd"]], how="left")


def detect_anomalies(panel: pd.DataFrame, train_mask_panel, method: Literal["iqr", "iforest"],
                     contamination: float = 0.05, seed: int = 42) -> pd.Series:
    train = np.asarray(train_mask_panel, dtype=bool)
    if method == "iqr":
        q1, q3 = np.nanquantile(panel.loc[train, "avg_arr"], [0.25, 0.75])
        lo, hi = q1 - 1.5 * (q3 - q1), q3 + 1.5 * (q3 - q1)
        out = (panel["avg_arr"] < lo) | (panel["avg_arr"] > hi)
    elif method == "iforest":
        X = panel[PANEL_FEATS].fillna(panel.loc[train, PANEL_FEATS].median())
        iso = IsolationForest(contamination=contamination, random_state=seed, n_jobs=-1).fit(X[train])
        out = pd.Series(iso.predict(X) == -1, index=panel.index)
    else:
        raise ValueError(method)
    return out.astype(bool).rename(f"anomaly_{method}")


def anomaly_flag_feature(flights: pd.DataFrame, anomalies: pd.Series, lag_days: int = 1) -> pd.Series:
    """1, если аэропорт вылета был аномальным в день D - lag_days (только прошлое)."""
    day = flights["FlightDate"] - pd.Timedelta(days=lag_days)
    idx = pd.MultiIndex.from_arrays([flights["Dep_Airport"].astype(str).to_numpy(), day.to_numpy()])
    vals = anomalies.reindex(idx).fillna(False).astype(np.float32).to_numpy()
    return pd.Series(vals, index=flights.index, name=f"prev_day_{anomalies.name or 'anomaly'}")

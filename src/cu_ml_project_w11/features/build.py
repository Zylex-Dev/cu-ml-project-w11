"""Сборка матрицы признаков по группам G0–G5."""

import json
from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from cu_ml_project_w11.data.load import load_airports, load_cancelled, load_flights, load_weather
from cu_ml_project_w11.data.schema import assert_no_forbidden
from cu_ml_project_w11.data.split import assign_split
from cu_ml_project_w11.features.calendar import calendar_features
from cu_ml_project_w11.features.congestion import congestion_features
from cu_ml_project_w11.features.history import HISTORY_KEYS, history_features
from cu_ml_project_w11.features.route import route_features
from cu_ml_project_w11.features.weather import weather_features
from cu_ml_project_w11.paths import PROCESSED_DIR

ALL_GROUPS = ("G0", "G1", "G2", "G3", "G4", "G5")
G0_CAT = ["Airline", "Dep_Airport", "Arr_Airport", "route", "Manufacturer", "Model", "Distance_type"]
G0_NUM = ["Aicraft_age", "Day_Of_Week"]


@dataclass
class FeatureSet:
    X: pd.DataFrame
    y: pd.Series
    split: pd.Series
    dates: pd.Series
    cat_cols: list[str]
    num_cols: list[str]
    groups: dict[str, list[str]] = field(default_factory=dict)

    def columns_of(self, group: str) -> list[str]:
        return list(self.groups.get(group, []))

    def select(self, columns: Sequence[str]) -> "FeatureSet":
        cols = list(columns)
        return FeatureSet(self.X[cols], self.y, self.split, self.dates,
                          [c for c in self.cat_cols if c in cols], [c for c in self.num_cols if c in cols],
                          {g: [c for c in cs if c in cols] for g, cs in self.groups.items()})


def _g0(flights: pd.DataFrame, include_deptime: bool) -> pd.DataFrame:
    out = pd.DataFrame(index=flights.index)
    for c in G0_CAT:
        if c == "route":
            s = flights["Dep_Airport"].astype(str) + "-" + flights["Arr_Airport"].astype(str)
        else:
            s = flights[c].astype(str)
        out[c] = pd.Categorical(s, categories=sorted(s.unique()))  # единые уровни для всех сплитов
    if include_deptime:
        s = flights["DepTime_label"].astype(str)
        out["DepTime_label"] = pd.Categorical(s, categories=sorted(s.unique()))
    for c in G0_NUM:
        out[c] = flights[c].astype(np.float32)
    return out


def _compute(flights, cancelled, weather, airports, history_lag, weather_lag, include_deptime):
    split = assign_split(flights["FlightDate"])
    train = split == "train"
    prior = float(flights.loc[train, "late"].mean())
    parts = {
        "G0": _g0(flights, include_deptime),
        "G1": calendar_features(flights["FlightDate"]),
        "G2": congestion_features(flights, cancelled, train),
        "G3": pd.concat([history_features(flights, keys, p, lag_days=history_lag, prior=prior, cancelled=cancelled)
                         for p, keys in HISTORY_KEYS.items()], axis=1),
        "G4": weather_features(flights, weather, train, lag_days=weather_lag),
        "G5": route_features(flights, airports, train),
    }
    groups = {g: list(df.columns) for g, df in parts.items()}
    return pd.concat(parts.values(), axis=1), groups


def build_feature_matrix(groups: Sequence[str] = ALL_GROUPS, *, history_lag: int = 1, weather_lag: int = 0,
                         include_deptime: bool = False, flights: pd.DataFrame | None = None,
                         cancelled: pd.DataFrame | None = None, weather: pd.DataFrame | None = None,
                         airports: pd.DataFrame | None = None, cache: bool = True) -> FeatureSet:
    flights = load_flights() if flights is None else flights
    tag = f"h{history_lag}_w{weather_lag}{'_dt' if include_deptime else ''}"
    path, meta = PROCESSED_DIR / f"features_{tag}.parquet", PROCESSED_DIR / f"features_{tag}.json"
    if cache and path.exists() and meta.exists():
        X, all_groups = pd.read_parquet(path), json.loads(meta.read_text())
    else:
        X, all_groups = _compute(
            flights,
            load_cancelled() if cancelled is None else cancelled,
            load_weather() if weather is None else weather,
            load_airports() if airports is None else airports,
            history_lag, weather_lag, include_deptime,
        )
        if cache:
            PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
            X.to_parquet(path)
            meta.write_text(json.dumps(all_groups))
    X.index = flights.index

    chosen = {g: all_groups[g] for g in groups}
    cols = [c for g in groups for c in all_groups[g]]
    X = X[cols]
    assert_no_forbidden(X, allow=["DepTime_label"] if include_deptime else [])
    cat_cols = [c for c in cols if isinstance(X[c].dtype, pd.CategoricalDtype)]
    num_cols = [c for c in cols if c not in cat_cols]
    return FeatureSet(X, flights["late"].astype(np.int8), assign_split(flights["FlightDate"]),
                      flights["FlightDate"], cat_cols, num_cols, chosen)

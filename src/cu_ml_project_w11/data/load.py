"""Загрузка исходных CSV с кэшем в parquet (data/interim)."""

from pathlib import Path

import numpy as np
import pandas as pd

from cu_ml_project_w11.paths import INTERIM_DIR, RAW_DIR

_CAT_COLS = ["Airline", "Tail_Number", "Dep_Airport", "Dep_CityName", "DepTime_label", "Dep_Delay_Type",
             "Arr_Airport", "Arr_CityName", "Arr_Delay_Type", "Distance_type", "Manufacturer", "Model"]


def _cached(name: str, cache_dir: Path, read) -> pd.DataFrame:
    path = cache_dir / f"{name}.parquet"
    if path.exists():
        return pd.read_parquet(path)
    df = read()
    cache_dir.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path, index=False)
    return df


def _prepare(df: pd.DataFrame) -> pd.DataFrame:
    df["FlightDate"] = pd.to_datetime(df["FlightDate"])
    for c in _CAT_COLS:
        if c in df:
            df[c] = df[c].astype("category")
    return df


def load_flights(raw_dir: Path = RAW_DIR, cache_dir: Path = INTERIM_DIR) -> pd.DataFrame:
    def read():
        df = _prepare(pd.read_csv(raw_dir / "US_flights_2023.csv"))
        df["late"] = (df["Arr_Delay"] > 15).astype(np.int8)
        return df.sort_values("FlightDate", kind="stable").reset_index(drop=True)

    return _cached("flights_2023", cache_dir, read)


def load_cancelled(raw_dir: Path = RAW_DIR, cache_dir: Path = INTERIM_DIR) -> pd.DataFrame:
    def read():
        df = _prepare(pd.read_csv(raw_dir / "Cancelled_Diverted_2023.csv"))
        return df.sort_values("FlightDate", kind="stable").reset_index(drop=True)

    return _cached("cancelled_diverted_2023", cache_dir, read)


def load_weather(raw_dir: Path = RAW_DIR, cache_dir: Path = INTERIM_DIR) -> pd.DataFrame:
    return _cached("weather_2023", cache_dir,
                   lambda: pd.read_csv(raw_dir / "weather_meteo_by_airport.csv", parse_dates=["time"]))


def load_airports(raw_dir: Path = RAW_DIR, cache_dir: Path = INTERIM_DIR) -> pd.DataFrame:
    return _cached("airports", cache_dir, lambda: pd.read_csv(raw_dir / "airports_geolocation.csv"))

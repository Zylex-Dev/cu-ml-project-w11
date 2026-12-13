import numpy as np
import pandas as pd
import pytest


def make_flights(n_days: int = 40, per_day: int = 30, seed: int = 0, start: str = "2023-01-01") -> pd.DataFrame:
    """Синтетические рейсы в формате US_flights_2023 (только нужные колонки)."""
    rng = np.random.default_rng(seed)
    dates = pd.date_range(start, periods=n_days, freq="D")
    n = n_days * per_day
    df = pd.DataFrame({
        "FlightDate": np.repeat(dates, per_day),
        "Day_Of_Week": 1,
        "Airline": rng.choice(["AA", "DL", "UA"], n),
        "Tail_Number": rng.choice([f"N{i}" for i in range(10)], n),
        "Dep_Airport": rng.choice(["ATL", "JFK", "LAX"], n),
        "Arr_Airport": rng.choice(["ORD", "DEN"], n),
        "DepTime_label": rng.choice(["Morning", "Evening"], n),
        "Distance_type": "Short Haul >1500Mi",
        "Manufacturer": rng.choice(["BOEING", "AIRBUS"], n),
        "Model": rng.choice(["B737", "A320"], n),
        "Aicraft_age": rng.integers(1, 30, n),
        "Flight_Duration": rng.integers(60, 300, n),
        "Arr_Delay": rng.integers(-20, 60, n),
        "Dep_Delay": 0,
        "Delay_Carrier": rng.integers(0, 10, n),
        "Delay_Weather": rng.integers(0, 10, n),
        "Delay_NAS": rng.integers(0, 10, n),
        "Delay_Security": 0,
        "Delay_LastAircraft": rng.integers(0, 10, n),
    })
    for c in ["Airline", "Tail_Number", "Dep_Airport", "Arr_Airport", "DepTime_label",
              "Distance_type", "Manufacturer", "Model"]:
        df[c] = df[c].astype("category")
    df["late"] = (df["Arr_Delay"] > 15).astype(np.int8)
    return df


@pytest.fixture
def flights():
    return make_flights()

"""Погода в аэропортах вылета и прилёта (G4). lag_days=0 — «идеальный прогноз» на день D."""

import numpy as np
import pandas as pd

_VARS = ["tavg", "tmin", "tmax", "prcp", "snow", "wspd", "pres", "wdir"]


def weather_features(flights: pd.DataFrame, weather: pd.DataFrame, train_mask: pd.Series,
                     lag_days: int = 0) -> pd.DataFrame:
    w = weather.copy()
    w["airport_id"] = w["airport_id"].astype(str)
    train_dates = pd.DatetimeIndex(flights.loc[train_mask, "FlightDate"].unique())
    tw = w[w.time.isin(train_dates)]
    norm = tw.groupby(["airport_id", tw.time.dt.month])["tavg"].mean().rename("norm")
    norm.index = norm.index.set_names(["airport_id", "m"])
    w["m"] = w.time.dt.month
    w = w.merge(norm, left_on=["airport_id", "m"], right_index=True, how="left")
    w["tavg_anom"] = w["tavg"] - w["norm"]
    w["is_snow"] = (w["snow"] > 0).astype(float)
    w["is_heavy_rain"] = (w["prcp"] > 10).astype(float)
    w["is_strong_wind"] = (w["wspd"] > 30).astype(float)
    cols = _VARS + ["is_snow", "is_heavy_rain", "is_strong_wind", "tavg_anom"]
    w = w.set_index(["airport_id", "time"])[cols]

    day = flights["FlightDate"] - pd.Timedelta(days=lag_days)
    out = []
    for side, col in (("dep", "Dep_Airport"), ("arr", "Arr_Airport")):
        idx = pd.MultiIndex.from_arrays([flights[col].astype(str).to_numpy(), day.to_numpy()])
        part = w.reindex(idx)
        part.columns = [f"{side}_{c}" for c in cols]
        part.index = flights.index
        out.append(part)
    return pd.concat(out, axis=1).astype(np.float32)

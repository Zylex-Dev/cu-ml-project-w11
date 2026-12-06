"""Погода в аэропортах вылета и прилёта (G4). lag_days=0 — «идеальный прогноз» на день D."""

import numpy as np
import pandas as pd

_VARS = ["tavg", "tmin", "tmax", "prcp", "snow", "wspd", "pres", "wdir"]


def weather_features(flights: pd.DataFrame, weather: pd.DataFrame, train_mask: pd.Series | None = None,
                     lag_days: int = 0) -> pd.DataFrame:
    w = weather.copy()
    w["airport_id"] = w["airport_id"].astype(str)
    # Отклонение от нормы = tavg минус средняя tavg аэропорта за 30 прошлых дней (только прошлое,
    # работает для любого месяца, в отличие от норм по месяцам из train).
    w = w.sort_values(["airport_id", "time"])
    past = (w.groupby("airport_id")["tavg"]
            .transform(lambda s: s.shift(1).rolling(30, min_periods=7).mean()))
    w["tavg_anom"] = w["tavg"] - past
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

"""Загруженность по расписанию дня D (G2). Отменённые рейсы тоже в расписании — учитываем их."""

import numpy as np
import pandas as pd

_GROUPS = {
    "dep_n_day": ["Dep_Airport"],
    "arr_n_day": ["Arr_Airport"],
    "airline_dep_n_day": ["Airline", "Dep_Airport"],
    "tail_legs_day": ["Tail_Number"],
}


def _str(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    return pd.DataFrame({c: df[c].astype(str).to_numpy() for c in cols} | {"FlightDate": df["FlightDate"].to_numpy()})


def congestion_features(flights: pd.DataFrame, cancelled: pd.DataFrame | None, train_mask: pd.Series) -> pd.DataFrame:
    cols = ["Dep_Airport", "Arr_Airport", "Airline", "Tail_Number"]
    sched = _str(flights, cols)
    allf = pd.concat([sched, _str(cancelled, cols)], ignore_index=True) if cancelled is not None and len(cancelled) else sched
    train_dates = set(flights.loc[train_mask, "FlightDate"].unique())
    out = pd.DataFrame(index=flights.index)
    for name, keys in _GROUPS.items():
        cnt = allf.groupby(keys + ["FlightDate"]).size().rename(name)
        out[name] = sched.merge(cnt, left_on=keys + ["FlightDate"], right_index=True, how="left")[name].to_numpy()
        if name in ("dep_n_day", "arr_n_day"):
            c = cnt.reset_index()
            norm = c[c.FlightDate.isin(train_dates)].groupby(keys)[name].mean().rename("norm")
            nn = sched[keys].merge(norm, left_on=keys, right_index=True, how="left")["norm"].to_numpy()
            out[name.replace("_n_day", "_load_ratio")] = np.where(np.isnan(nn), 1.0, out[name].to_numpy() / nn)
    return out.astype(np.float32)

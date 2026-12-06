"""Маршрут и география (G5). Длительность маршрута — среднее по train вместо фактической."""

import numpy as np
import pandas as pd

_R = 6371.0


def route_features(flights: pd.DataFrame, airports: pd.DataFrame, train_mask: pd.Series) -> pd.DataFrame:
    geo = airports.set_index("IATA_CODE")[["LATITUDE", "LONGITUDE"]]
    dep, arr = flights["Dep_Airport"].astype(str), flights["Arr_Airport"].astype(str)
    out = pd.DataFrame(index=flights.index)
    out["dep_lat"], out["dep_lon"] = geo.LATITUDE.reindex(dep).to_numpy(), geo.LONGITUDE.reindex(dep).to_numpy()
    out["arr_lat"], out["arr_lon"] = geo.LATITUDE.reindex(arr).to_numpy(), geo.LONGITUDE.reindex(arr).to_numpy()
    p1, p2 = np.radians(out.dep_lat), np.radians(out.arr_lat)
    dl = np.radians(out.arr_lon - out.dep_lon)
    a = np.sin((p2 - p1) / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2) ** 2
    out["distance_km"] = 2 * _R * np.arcsin(np.sqrt(a))

    route = dep + "-" + arr
    dur = flights["Flight_Duration"].astype(float)
    by_route = dur[train_mask].groupby(route[train_mask]).mean()
    dist_type = flights["Distance_type"].astype(str)
    by_type = dur[train_mask].groupby(dist_type[train_mask]).mean()
    rm = by_route.reindex(route).to_numpy()
    fallback = by_type.reindex(dist_type).fillna(dur[train_mask].mean()).to_numpy()
    out["route_mean_duration"] = np.where(np.isnan(rm), fallback, rm)
    return out.astype(np.float32)

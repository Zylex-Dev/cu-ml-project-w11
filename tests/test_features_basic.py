import numpy as np
import pandas as pd

from cu_ml_project_w11.features.calendar import calendar_features
from cu_ml_project_w11.features.congestion import congestion_features
from cu_ml_project_w11.features.route import route_features
from cu_ml_project_w11.features.weather import weather_features
from tests.conftest import make_flights

AIRPORTS = pd.DataFrame({
    "IATA_CODE": ["ATL", "JFK", "LAX", "ORD", "DEN"],
    "LATITUDE": [33.6367, 40.6398, 33.9425, 41.9786, 39.8617],
    "LONGITUDE": [-84.4281, -73.7789, -118.4081, -87.9048, -104.6731],
})


def _weather(flights, seed=0):
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2022-12-25", flights.FlightDate.max())
    rows = [(a, d) for a in AIRPORTS.IATA_CODE for d in dates]
    w = pd.DataFrame(rows, columns=["airport_id", "time"])
    for c in ["tavg", "tmin", "tmax", "prcp", "snow", "wspd", "pres", "wdir"]:
        w[c] = rng.normal(10, 5, len(w)).round(1)
    return w


def test_calendar_thanksgiving():
    c = calendar_features(pd.Series(pd.to_datetime(["2023-11-23", "2023-11-22", "2023-07-04"])))
    assert c.loc[0, "is_holiday"] == 1 and c.loc[2, "is_holiday"] == 1
    assert c.loc[1, "days_to_holiday"] == 1
    assert {"month", "dow", "doy", "week", "days_from_holiday"} <= set(c.columns)


def test_congestion_counts_cancelled():
    f = make_flights(n_days=3, per_day=3)
    f["Dep_Airport"] = pd.Categorical(["ATL"] * len(f))
    canc = f[f.FlightDate == "2023-01-02"].head(2).copy()
    canc["Cancelled"], canc["Diverted"] = 1.0, 0.0
    train = pd.Series(True, index=f.index)
    g = congestion_features(f, canc, train)
    assert (g.loc[f.FlightDate == "2023-01-02", "dep_n_day"] == 5).all()
    assert (g.loc[f.FlightDate == "2023-01-01", "dep_n_day"] == 3).all()
    assert {"arr_n_day", "airline_dep_n_day", "tail_legs_day", "dep_load_ratio", "arr_load_ratio"} <= set(g.columns)


def test_route_mean_duration_train_only(flights):
    train = flights.FlightDate < "2023-01-20"
    a = route_features(flights, AIRPORTS, train)
    changed = flights.copy()
    changed.loc[~train, "Flight_Duration"] = 10_000
    b = route_features(changed, AIRPORTS, train)
    pd.testing.assert_series_equal(a["route_mean_duration"], b["route_mean_duration"])


def test_distance_known_pair():
    f = make_flights(n_days=1, per_day=1)
    f["Dep_Airport"] = pd.Categorical(["JFK"])
    f["Arr_Airport"] = pd.Categorical(["LAX"])
    r = route_features(f, AIRPORTS, pd.Series(True, index=f.index))
    assert 3970 <= r["distance_km"].iloc[0] <= 3990


def test_weather_lag(flights):
    w = _weather(flights)
    wf = weather_features(flights, w, flights.FlightDate < "2023-01-20", lag_days=1)
    i = flights.index[flights.FlightDate == "2023-01-10"][0]
    ap = flights.loc[i, "Dep_Airport"]
    expected = w[(w.airport_id == ap) & (w.time == "2023-01-09")].tavg.iloc[0]
    assert np.isclose(wf.loc[i, "dep_tavg"], expected)
    assert {"arr_tavg", "dep_is_snow", "dep_is_heavy_rain", "dep_is_strong_wind", "dep_tavg_anom"} <= set(wf.columns)


def test_weather_anom_uses_only_past_weather(flights):
    w = _weather(flights)
    a = weather_features(flights, w, flights.FlightDate < "2023-01-20")
    w2 = w.copy()
    w2.loc[w2.time > "2023-01-20", "tavg"] += 100
    b = weather_features(flights, w2, flights.FlightDate < "2023-01-20")
    on_d = flights.FlightDate == "2023-01-20"
    pd.testing.assert_series_equal(a.loc[on_d, "dep_tavg_anom"], b.loc[on_d, "dep_tavg_anom"])


def test_weather_anom_defined_outside_train_months():
    f = make_flights(n_days=90, per_day=5, start="2023-07-15")
    w = _weather(f)
    w = pd.concat([w, _weather(f).assign(time=lambda x: x.time - pd.Timedelta(days=200))]).drop_duplicates(["airport_id", "time"])
    wf = weather_features(f, w, f.FlightDate < "2023-08-31")
    assert not wf.loc[f.FlightDate >= "2023-09-01", "dep_tavg_anom"].isna().any()

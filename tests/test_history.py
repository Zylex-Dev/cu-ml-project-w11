import numpy as np
import pandas as pd

from cu_ml_project_w11.features.history import history_features
from tests.conftest import make_flights

D = pd.Timestamp("2023-01-20")
KEYS = ["Dep_Airport"]


def _flip_from(df, day, until=None):
    df = df.copy()
    m = df.FlightDate >= day if until is None else (df.FlightDate >= day) & (df.FlightDate <= until)
    df.loc[m, "late"] = 1 - df.loc[m, "late"]
    df.loc[m, "Arr_Delay"] = df.loc[m, "Arr_Delay"] + 500
    df.loc[m, "Delay_Weather"] = 999
    return df


def test_history_no_leak_same_day(flights):
    a = history_features(flights, KEYS, "dep", lag_days=1)
    b = history_features(_flip_from(flights, D), KEYS, "dep", lag_days=1)
    on_d = flights.FlightDate == D
    pd.testing.assert_frame_equal(a[on_d], b[on_d])
    # а следующий день уже должен меняться — признак реально смотрит в прошлое
    nxt = flights.FlightDate == D + pd.Timedelta(days=1)
    assert not a[nxt].equals(b[nxt])


def test_history_lag2_ignores_previous_day(flights):
    prev = D - pd.Timedelta(days=1)
    changed = _flip_from(flights, prev, until=prev)
    on_d = flights.FlightDate == D
    a2 = history_features(flights, KEYS, "dep", lag_days=2)
    b2 = history_features(changed, KEYS, "dep", lag_days=2)
    pd.testing.assert_frame_equal(a2[on_d], b2[on_d])
    a1 = history_features(flights, KEYS, "dep", lag_days=1)
    b1 = history_features(changed, KEYS, "dep", lag_days=1)
    assert not a1[on_d].equals(b1[on_d])


def test_history_uses_calendar_days():
    df = make_flights(n_days=40, per_day=2)
    df["Tail_Number"] = df["Tail_Number"].cat.add_categories(["RARE"])
    df.loc[[0], "Tail_Number"] = "RARE"                       # 1 января
    idx20 = df.index[df.FlightDate == "2023-01-20"][0]
    df.loc[[idx20], "Tail_Number"] = "RARE"                   # 20 января
    h = history_features(df, ["Tail_Number"], "tail", windows=(7, 28))
    assert h.loc[idx20, "tail_n_7d"] == 0
    assert h.loc[idx20, "tail_n_28d"] == 1


def test_history_unseen_key_gets_prior(flights):
    first = flights.FlightDate == flights.FlightDate.min()
    h = history_features(flights, KEYS, "dep", prior=0.2)
    assert (h.loc[first, "dep_late_rate_7d"] == 0.2).all()
    assert (h.loc[first, "dep_n_7d"] == 0).all()
    assert not h.filter(like="late_rate").isna().any().any()


def test_history_values():
    df = pd.DataFrame({
        "FlightDate": pd.to_datetime(["2023-01-01"] * 2 + ["2023-01-02"] * 4 + ["2023-01-03"]),
        "Dep_Airport": pd.Categorical(["X"] * 7),
        "late": np.array([1, 0, 1, 1, 0, 0, 0], dtype=np.int8),
        "Arr_Delay": [30, 0, 20, 40, 0, -10, 5],
        "Delay_Carrier": 0, "Delay_Weather": [0, 0, 10, 0, 0, 0, 0], "Delay_NAS": [0, 0, 10, 20, 0, 0, 0],
        "Delay_Security": 0, "Delay_LastAircraft": 0,
    })
    h = history_features(df, KEYS, "dep", windows=(1, 28), prior=0.2, m=20.0)
    last = h.iloc[-1]
    assert np.isclose(last["dep_late_rate_1d"], (2 + 20 * 0.2) / (4 + 20))
    assert last["dep_n_1d"] == 4
    assert np.isclose(last["dep_mean_delay_1d"], (20 + 40 + 0 - 10) / 4)
    assert last["dep_n_28d"] == 6
    assert np.isclose(last["dep_weather_share_28d"], 10 / 40)
    assert np.isclose(last["dep_nas_share_28d"], 30 / 40)
    assert np.isnan(h.iloc[0]["dep_mean_delay_1d"])


def test_cancel_rate_uses_cancelled(flights):
    prev = D - pd.Timedelta(days=1)
    canc = flights[flights.FlightDate == prev].head(5).copy()
    canc["Dep_Airport"] = "ATL"
    canc["Cancelled"] = 1.0
    canc["Diverted"] = 0.0
    on_d = (flights.FlightDate == D) & (flights.Dep_Airport == "ATL")
    base = history_features(flights, KEYS, "dep", cancelled=canc.iloc[:0])
    with_c = history_features(flights, KEYS, "dep", cancelled=canc)
    assert (with_c.loc[on_d, "dep_cancel_rate_28d"] > base.loc[on_d, "dep_cancel_rate_28d"]).all()

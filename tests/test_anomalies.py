import numpy as np
import pandas as pd

from cu_ml_project_w11.evaluation.anomalies import airport_day_panel, anomaly_flag_feature, detect_anomalies
from tests.conftest import make_flights
from tests.test_features_basic import _weather


def test_panel_one_row_per_airport_day(flights):
    p = airport_day_panel(flights, _weather(flights))
    assert not p.index.duplicated().any()
    assert p["n_flights"].sum() == len(flights)
    assert {"avg_arr", "w_sum", "c_sum", "tavg", "prcp", "snow", "wspd"} <= set(p.columns)


def test_iqr_thresholds_train_only(flights):
    p = airport_day_panel(flights, _weather(flights))
    train = p.index.get_level_values("time") < "2023-01-20"
    a = detect_anomalies(p, train, "iqr")
    p2 = p.copy()
    p2.loc[~train, "avg_arr"] = 10_000  # экстремальные значения вне train не сдвигают пороги
    b = detect_anomalies(p2, train, "iqr")
    pd.testing.assert_series_equal(a[train], b[train])
    assert b[~train].all()


def test_iforest_runs_with_contamination(flights):
    p = airport_day_panel(flights, _weather(flights))
    train = p.index.get_level_values("time") < "2023-01-20"
    a = detect_anomalies(p, train, "iforest", contamination=0.1)
    assert a.dtype == bool and 0 < a[train].mean() <= 0.2


def test_anomaly_flag_is_lagged():
    f = make_flights(n_days=5, per_day=4)
    f["Dep_Airport"] = pd.Categorical(["ATL"] * len(f))
    idx = pd.MultiIndex.from_product([["ATL"], pd.date_range("2023-01-01", periods=5)], names=["airport_id", "time"])
    an = pd.Series(False, index=idx)
    an[("ATL", pd.Timestamp("2023-01-03"))] = True
    flag = anomaly_flag_feature(f, an, lag_days=1)
    assert (flag[f.FlightDate == "2023-01-04"] == 1).all()
    assert (flag[f.FlightDate == "2023-01-03"] == 0).all()

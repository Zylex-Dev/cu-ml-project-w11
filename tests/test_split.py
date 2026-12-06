import pandas as pd
import pytest

from cu_ml_project_w11.data.schema import FORBIDDEN_COLUMNS, assert_no_forbidden
from cu_ml_project_w11.data.split import assign_split, get_split


def test_assign_split_boundaries():
    dates = pd.Series(pd.to_datetime(["2023-08-31", "2023-09-01", "2023-10-31", "2023-11-01"]))
    assert assign_split(dates).tolist() == ["train", "val", "val", "test"]


def test_splits_do_not_overlap_and_cover_2023():
    dates = pd.Series(pd.date_range("2023-01-01", "2023-12-31", freq="D"))
    labels = assign_split(dates)
    assert labels.notna().all()
    assert set(labels) == {"train", "val", "test"}
    assert (labels[dates < "2023-09-01"] == "train").all()
    assert (labels[dates >= "2023-11-01"] == "test").all()


def test_get_split_refuses_test():
    df = pd.DataFrame({"FlightDate": pd.to_datetime(["2023-01-05", "2023-11-05", "2023-12-31"])})
    with pytest.raises(PermissionError):
        get_split(df, "test")
    out = get_split(df, "test", allow_test=True)
    assert out.FlightDate.dt.month.isin([11, 12]).all() and len(out) == 2


def test_assert_no_forbidden():
    assert "Dep_Delay" in FORBIDDEN_COLUMNS and "Flight_Duration" in FORBIDDEN_COLUMNS
    with pytest.raises(ValueError):
        assert_no_forbidden(pd.DataFrame({"Dep_Delay": [1], "x": [2]}))
    with pytest.raises(ValueError):
        assert_no_forbidden(pd.DataFrame({"DepTime_label": ["Morning"]}))
    assert_no_forbidden(pd.DataFrame({"DepTime_label": ["Morning"]}), allow=["DepTime_label"])

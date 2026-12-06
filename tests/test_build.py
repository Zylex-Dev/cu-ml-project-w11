import pandas as pd

from cu_ml_project_w11.data.schema import FORBIDDEN_COLUMNS
from cu_ml_project_w11.features.build import build_feature_matrix
from tests.conftest import make_flights
from tests.test_features_basic import AIRPORTS, _weather


def _build(groups=("G0", "G1", "G2", "G3", "G4", "G5"), **kw):
    f = make_flights(n_days=365, per_day=6, seed=1)
    return f, build_feature_matrix(groups, flights=f, cancelled=f.iloc[:0].assign(Cancelled=1.0, Diverted=0.0),
                                   weather=_weather(f), airports=AIRPORTS, cache=False, **kw)


def test_build_no_forbidden_columns():
    _, fs = _build()
    assert not (set(fs.X.columns) & (FORBIDDEN_COLUMNS | {"DepTime_label"}))


def test_build_deptime_optional():
    _, fs = _build(include_deptime=True)
    assert "DepTime_label" in fs.X.columns and "DepTime_label" in fs.cat_cols


def test_build_rows_aligned():
    f, fs = _build()
    assert len(fs.X) == len(f)
    assert (fs.y.to_numpy() == f.late.to_numpy()).all()
    assert set(fs.split.unique()) == {"train", "val", "test"}
    assert set(fs.cat_cols) | set(fs.num_cols) == set(fs.X.columns)


def test_categories_consistent_across_splits():
    _, fs = _build()
    tr, va = fs.X[fs.split == "train"], fs.X[fs.split == "val"]
    for c in fs.cat_cols:
        assert list(tr[c].cat.categories) == list(va[c].cat.categories)


def test_groups_select_columns():
    _, fs = _build(("G0",))
    assert not any(c.startswith(("dep_late_rate", "dep_tavg")) for c in fs.X.columns)
    assert "route" in fs.X.columns
    _, full = _build()
    assert set(full.columns_of("G3")) and set(full.columns_of("G3")) <= set(full.X.columns)
    assert "dep_tavg" in full.columns_of("G4")

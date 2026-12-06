import numpy as np
import pandas as pd
import pytest

from cu_ml_project_w11.features.build import FeatureSet
from cu_ml_project_w11.models.train import fit_eval
from cu_ml_project_w11.models.zoo import MODEL_NAMES


def synthetic_fs(n=5000, seed=0) -> FeatureSet:
    rng = np.random.default_rng(seed)
    dates = pd.Series(pd.to_datetime("2023-01-01") + pd.to_timedelta(rng.integers(0, 365, n), unit="D"))
    sig = rng.normal(size=n)
    cat = rng.choice([f"c{i}" for i in range(40)], n)  # >30 уровней -> target encoding в logreg
    bad = np.isin(cat, [f"c{i}" for i in range(10)])
    logit = 1.5 * sig + 2.0 * bad - 1.5
    y = pd.Series((rng.random(n) < 1 / (1 + np.exp(-logit))).astype(np.int8))
    X = pd.DataFrame({
        "sig": sig.astype(np.float32),
        "noise": rng.normal(size=n).astype(np.float32),
        "with_nan": np.where(rng.random(n) < 0.1, np.nan, rng.normal(size=n)).astype(np.float32),
        "cat": pd.Categorical(cat, categories=sorted(set(cat))),
        "small_cat": pd.Categorical(rng.choice(["a", "b"], n)),
    })
    from cu_ml_project_w11.data.split import assign_split
    return FeatureSet(X, y, assign_split(dates), dates, ["cat", "small_cat"], ["sig", "noise", "with_nan"],
                      {"G0": list(X.columns)})


@pytest.mark.parametrize("name", MODEL_NAMES)
def test_all_models_learn_signal(name):
    fs = synthetic_fs()
    model, m = fit_eval(name, fs, params={"n_estimators": 100} if name in ("rf",) else None)
    assert m["roc_auc"] > 0.7
    assert m["n_train"] == int((fs.split == "train").sum())


def test_fit_eval_sample_and_masks():
    fs = synthetic_fs()
    tr = (fs.dates < "2023-06-01").to_numpy()
    va = ((fs.dates >= "2023-06-01") & (fs.dates < "2023-07-01")).to_numpy()
    _, m = fit_eval("logreg", fs, train_mask=tr, val_mask=va, train_sample=1000)
    assert m["n_train"] == 1000 and m["n_val"] == va.sum()


def test_fit_eval_refuses_test_rows():
    fs = synthetic_fs()
    test = (fs.split == "test").to_numpy()
    tr = (fs.split == "train").to_numpy()
    with pytest.raises(PermissionError):
        fit_eval("logreg", fs, val_mask=test)
    with pytest.raises(PermissionError):
        fit_eval("logreg", fs, train_mask=tr | test)
    _, m = fit_eval("logreg", fs, val_mask=test, allow_test=True)
    assert m["n_val"] == test.sum()


def test_save_model_to_custom_dir(tmp_path):
    from cu_ml_project_w11.models.train import save_model
    path = save_model({"a": 1}, "m", out_dir=tmp_path)
    assert path == tmp_path / "m.joblib" and path.exists()

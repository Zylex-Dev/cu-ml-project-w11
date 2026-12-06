import numpy as np

from cu_ml_project_w11.models import tune as tune_mod
from cu_ml_project_w11.models.tune import rolling_check, save_params, tune
from tests.test_models import synthetic_fs


def test_tune_smoke():
    fs = synthetic_fs()
    study = tune("lgbm", fs, list(fs.X.columns), n_trials=3, train_sample=None)
    assert len(study.trials) == 3
    assert 0.5 < study.best_value <= 1


def test_tune_catboost_smoke():
    fs = synthetic_fs(n=2000)
    study = tune("catboost", fs, list(fs.X.columns), n_trials=2, train_sample=None, fixed={"iterations": 50})
    assert len(study.trials) == 2


def test_rolling_check_never_touches_test(monkeypatch):
    fs = synthetic_fs()
    seen = []

    def fake_fit_eval(name, fs_, features=None, params=None, train_sample=None, seed=42, train_mask=None, val_mask=None):
        seen.append(fs_.dates[np.asarray(train_mask) | np.asarray(val_mask)])
        return None, {"roc_auc": 0.6}

    monkeypatch.setattr(tune_mod, "fit_eval", fake_fit_eval)
    aucs = rolling_check("lgbm", fs, list(fs.X.columns), {})
    assert aucs == [0.6, 0.6]
    for d in seen:
        assert (d < "2023-09-01").all()


def test_save_params(tmp_path, monkeypatch):
    monkeypatch.setattr(tune_mod, "CONFIGS_DIR", tmp_path)
    path = save_params("lgbm", {"num_leaves": 63}, {"roc_auc": 0.7})
    assert path.exists() and "num_leaves: 63" in path.read_text()


def test_save_params_to_custom_dir(tmp_path):
    path = save_params("lgbm", {"num_leaves": 63}, {"roc_auc": 0.7}, out_dir=tmp_path)
    assert path.parent == tmp_path and path.exists()

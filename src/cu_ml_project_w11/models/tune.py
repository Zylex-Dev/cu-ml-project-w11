"""Подбор гиперпараметров (Optuna) по val ROC-AUC и проверка устойчивости на скользящих окнах."""

from typing import Literal

import numpy as np
import optuna
import yaml

from cu_ml_project_w11.data.split import ROLLING_FOLDS
from cu_ml_project_w11.features.build import FeatureSet
from cu_ml_project_w11.models.train import fit_eval
from cu_ml_project_w11.paths import CONFIGS_DIR


def _space(name: str, t: optuna.Trial) -> dict:
    if name == "lgbm":
        return {
            "learning_rate": t.suggest_float("learning_rate", 0.02, 0.2, log=True),
            "num_leaves": t.suggest_int("num_leaves", 31, 511, log=True),
            "min_child_samples": t.suggest_int("min_child_samples", 20, 2000, log=True),
            "colsample_bytree": t.suggest_float("colsample_bytree", 0.3, 1.0),
            "subsample": t.suggest_float("subsample", 0.5, 1.0),
            "reg_lambda": t.suggest_float("reg_lambda", 1e-3, 30, log=True),
            "reg_alpha": t.suggest_float("reg_alpha", 1e-3, 10, log=True),
            "scale_pos_weight": t.suggest_float("scale_pos_weight", 1.0, 4.0),
            "cat_smooth": t.suggest_float("cat_smooth", 1, 100, log=True),
            "min_data_per_group": t.suggest_int("min_data_per_group", 20, 500, log=True),
        }
    if name == "catboost":
        return {
            "learning_rate": t.suggest_float("learning_rate", 0.03, 0.2, log=True),
            "depth": t.suggest_int("depth", 4, 10),
            "l2_leaf_reg": t.suggest_float("l2_leaf_reg", 1, 30, log=True),
            "random_strength": t.suggest_float("random_strength", 0, 5),
            "bagging_temperature": t.suggest_float("bagging_temperature", 0, 1),
            "auto_class_weights": t.suggest_categorical("auto_class_weights", ["None", "SqrtBalanced", "Balanced"]),
        }
    raise ValueError(name)


def _clean(params: dict) -> dict:
    return {k: (None if v == "None" else v) for k, v in params.items()}


def tune(name: Literal["lgbm", "catboost"], fs: FeatureSet, features: list[str], n_trials: int,
         train_sample: int | None, seed: int = 42, storage: str | None = None,
         fixed: dict | None = None) -> optuna.Study:
    def objective(t):
        params = {**_clean(_space(name, t)), **(fixed or {})}
        _, m = fit_eval(name, fs, features, params, train_sample=train_sample, seed=seed)
        t.set_user_attr("metrics", {k: m[k] for k in ("roc_auc", "pr_auc", "logloss", "best_iteration") if k in m})
        return m["roc_auc"]

    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=seed),
                                study_name=f"stage3_{name}", storage=storage, load_if_exists=storage is not None)
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)
    return study


def best_params(study: optuna.Study) -> dict:
    return _clean(study.best_params)


def save_params(name: str, params: dict, metrics: dict, out_dir=None):
    out_dir = CONFIGS_DIR if out_dir is None else out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"tuned_{name}.yaml"
    path.write_text(yaml.safe_dump({"model": name, "params": params,
                                    "val_metrics": {k: float(v) for k, v in metrics.items()}},
                                   allow_unicode=True, sort_keys=False))
    return path


def rolling_check(name: str, fs: FeatureSet, features: list[str], params: dict,
                  folds=ROLLING_FOLDS, train_sample: int | None = None) -> list[float]:
    d = fs.dates
    aucs = []
    for tr_s, tr_e, va_s, va_e in folds:
        tr = ((d >= tr_s) & (d <= tr_e)).to_numpy()
        va = ((d >= va_s) & (d <= va_e)).to_numpy()
        _, m = fit_eval(name, fs, features, params, train_sample=train_sample, train_mask=tr, val_mask=va)
        aucs.append(m["roc_auc"])
    return aucs

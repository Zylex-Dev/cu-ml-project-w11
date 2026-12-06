"""Модели разных классов с единым интерфейсом fit / predict_proba.

Вся предобработка внутри пайплайна — обучается только на train-части.
"""

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import KFold
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler, TargetEncoder

MODEL_NAMES = ("logreg", "rf", "hgb", "lgbm", "catboost")
HIGH_CARD = 30

DEFAULTS = {
    "logreg": {"C": 1.0, "max_iter": 500},
    "rf": {"n_estimators": 300, "min_samples_leaf": 50, "max_features": "sqrt", "max_samples": 0.5},
    "hgb": {"max_iter": 500, "learning_rate": 0.1, "max_leaf_nodes": 63, "early_stopping": True},
    "lgbm": {"n_estimators": 3000, "learning_rate": 0.05, "num_leaves": 127, "min_child_samples": 200,
             "subsample": 0.8, "subsample_freq": 1, "colsample_bytree": 0.8, "reg_lambda": 1.0},
    "catboost": {"iterations": 3000, "learning_rate": 0.08, "depth": 8},
}


def _split_cats(X_cats: list[str], n_levels: dict[str, int]):
    high = [c for c in X_cats if n_levels.get(c, 0) > HIGH_CARD]
    return high, [c for c in X_cats if c not in high]


def _te():
    return TargetEncoder(target_type="binary", cv=KFold(5, shuffle=True, random_state=42))


class CatBoostModel:
    """CatBoost с переводом категорий в строки."""

    def __init__(self, cat_cols, **params):
        self.cat_cols, self.params = cat_cols, params
        self.model = CatBoostClassifier(**params, eval_metric="AUC", verbose=0, thread_count=-1,
                                        cat_features=cat_cols)

    def _prep(self, X):
        X = X.copy()
        for c in self.cat_cols:
            X[c] = X[c].astype(str)
        return X

    def fit(self, X, y, eval_set=None, early_stopping_rounds=None):
        es = None if eval_set is None else (self._prep(eval_set[0]), eval_set[1])
        self.model.fit(self._prep(X), y, eval_set=es, early_stopping_rounds=early_stopping_rounds)
        return self

    def predict_proba(self, X):
        return self.model.predict_proba(self._prep(X))

    @property
    def best_iteration_(self):
        return self.model.get_best_iteration()


def make_model(name: str, cat_cols: list[str], num_cols: list[str], params: dict | None = None,
               seed: int = 42, n_levels: dict[str, int] | None = None):
    p = {**DEFAULTS[name], **(params or {})}
    n_levels = n_levels or {}
    high, low = _split_cats(cat_cols, n_levels)
    num_pipe = make_pipeline(SimpleImputer(strategy="median"), StandardScaler())
    if name == "logreg":
        pre = ColumnTransformer([
            ("te", make_pipeline(_te(), StandardScaler()), high),
            ("ohe", OneHotEncoder(handle_unknown="ignore", min_frequency=20), low),
            ("num", num_pipe, num_cols),
        ])
        return Pipeline([("pre", pre), ("clf", LogisticRegression(**p, random_state=seed))])
    if name == "rf":
        pre = ColumnTransformer([("te", _te(), cat_cols),
                                 ("num", SimpleImputer(strategy="median"), num_cols)])
        return Pipeline([("pre", pre), ("clf", RandomForestClassifier(**p, n_jobs=-1, random_state=seed))])
    if name == "hgb":
        pre = ColumnTransformer([("te", _te(), cat_cols), ("num", "passthrough", num_cols)])
        return Pipeline([("pre", pre), ("clf", HistGradientBoostingClassifier(**p, random_state=seed))])
    if name == "lgbm":
        return LGBMClassifier(**p, random_state=seed, n_jobs=-1, verbose=-1)
    if name == "catboost":
        return CatBoostModel(cat_cols, **p, random_seed=seed)
    raise ValueError(f"Неизвестная модель: {name}")

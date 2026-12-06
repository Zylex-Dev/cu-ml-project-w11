"""Обучение на train (или подвыборке) и оценка на полном val."""

import time

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd

from cu_ml_project_w11.evaluation.metrics import evaluate
from cu_ml_project_w11.features.build import FeatureSet
from cu_ml_project_w11.models.zoo import make_model
from cu_ml_project_w11.paths import MODELS_DIR

ES_SHARE = 0.10  # последние 10% дат train — для ранней остановки бустингов
ES_ROUNDS = 100


def stratified_sample(idx: np.ndarray, y: np.ndarray, n: int, seed: int = 42) -> np.ndarray:
    if n is None or n >= len(idx):
        return idx
    rng = np.random.default_rng(seed)
    out = []
    for cls in (0, 1):
        cls_idx = idx[y[idx] == cls]
        k = int(round(n * len(cls_idx) / len(idx)))
        out.append(rng.choice(cls_idx, size=k, replace=False))
    return np.sort(np.concatenate(out))[:n]


def fit_eval(name: str, fs: FeatureSet, features: list[str] | None = None, params: dict | None = None,
             train_sample: int | None = None, seed: int = 42, train_mask=None, val_mask=None, allow_test: bool = False):
    feats = list(fs.X.columns) if features is None else list(features)
    cat = [c for c in fs.cat_cols if c in feats]
    num = [c for c in fs.num_cols if c in feats]
    y = fs.y.to_numpy()
    tr_mask = (fs.split == "train").to_numpy() if train_mask is None else np.asarray(train_mask)
    va_mask = (fs.split == "val").to_numpy() if val_mask is None else np.asarray(val_mask)
    is_test = (fs.split == "test").to_numpy()
    if not allow_test and (is_test & (tr_mask | va_mask)).any():
        raise PermissionError("Маска захватывает test-период; для этапа 4 передайте allow_test=True")
    tr_idx = stratified_sample(np.flatnonzero(tr_mask), y, train_sample, seed)
    va_idx = np.flatnonzero(va_mask)
    X = fs.X if feats == list(fs.X.columns) else fs.X[feats]  # без лишней копии 3 ГБ
    n_levels = {c: X[c].cat.categories.size for c in cat}
    model = make_model(name, cat, num, params, seed, n_levels)

    t0 = time.time()
    extra = {}
    if name in ("lgbm", "catboost"):
        d = fs.dates.to_numpy()[tr_idx].astype("int64")  # единица времени не важна, сравниваем числа
        cut = np.quantile(d, 1 - ES_SHARE)
        fit_i, es_i = tr_idx[d < cut], tr_idx[d >= cut]
        if name == "lgbm":
            model.fit(X.iloc[fit_i], y[fit_i], eval_X=(X.iloc[es_i],), eval_y=(y[es_i],), eval_metric="auc",
                      callbacks=[lgb.early_stopping(ES_ROUNDS, verbose=False)])
        else:
            model.fit(X.iloc[fit_i], y[fit_i], eval_set=(X.iloc[es_i], y[es_i]), early_stopping_rounds=ES_ROUNDS)
        extra["best_iteration"] = int(model.best_iteration_ or 0)
    else:
        model.fit(X.iloc[tr_idx], y[tr_idx])
    fit_s = time.time() - t0

    proba = model.predict_proba(X.iloc[va_idx])[:, 1]
    metrics = evaluate(y[va_idx], proba)
    metrics.update(n_train=len(tr_idx), n_val=len(va_idx), fit_seconds=round(fit_s, 1), **extra)
    return model, metrics


def save_model(model, name: str, out_dir=None):
    out_dir = MODELS_DIR if out_dir is None else out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{name}.joblib"
    joblib.dump(model, path)
    return path

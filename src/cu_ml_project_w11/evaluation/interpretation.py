"""Интерпретация моделей: TreeSHAP (LightGBM, CatBoost), LIME и отбор кейсов для локального разбора."""

from __future__ import annotations

import numpy as np
import pandas as pd
import shap
from catboost import Pool
from lime.lime_tabular import LimeTabularExplainer


def compute_lgbm_shap(model, X_sample: pd.DataFrame) -> tuple[np.ndarray, float]:
    """Точный TreeSHAP для LightGBM (возвращает матрицу вкладов для класса 1 и base value)."""
    explainer = shap.TreeExplainer(model)
    sv = explainer.shap_values(X_sample)
    ev = explainer.expected_value
    if isinstance(sv, list):
        sv = sv[1]
        ev = ev[1] if isinstance(ev, (list, np.ndarray)) else ev
    sv = np.asarray(sv, dtype=float)
    if sv.ndim == 3:
        sv = sv[:, :, 1]
    if isinstance(ev, (list, np.ndarray)):
        ev = float(ev[1] if len(ev) > 1 else ev[0])
    return sv, float(ev)


def compute_catboost_shap(cb_model, X_sample: pd.DataFrame) -> tuple[np.ndarray, float]:
    """Встроенный точный TreeSHAP для CatBoostModel (последний столбец — base value)."""
    X_prep = cb_model._prep(X_sample)
    pool = Pool(X_prep, cat_features=cb_model.cat_cols)
    raw = cb_model.model.get_feature_importance(pool, type="ShapValues")
    return raw[:, :-1].astype(float), float(raw[0, -1])


def select_case_studies(
    y_true: np.ndarray,
    proba: np.ndarray,
    threshold: float = 0.2237,
) -> dict[str, int]:
    """Выбрать 4 показательных наблюдения: уверенный TP, уверенный TN, ложная тревога FP, пропуск FN."""
    y = np.asarray(y_true, dtype=int)
    p = np.asarray(proba, dtype=float)
    pred = (p >= threshold).astype(int)

    tp_idx = np.flatnonzero((y == 1) & (pred == 1))
    tn_idx = np.flatnonzero((y == 0) & (pred == 0))
    fp_idx = np.flatnonzero((y == 0) & (pred == 1))
    fn_idx = np.flatnonzero((y == 1) & (pred == 0))

    # Берём не абсолютный максимум-выброс, а высокий перцентиль уверенности (реалистичный кейс)
    def pick_q(indices, q, fallback_pool):
        use = indices if len(indices) > 0 else fallback_pool
        order = use[np.argsort(p[use])]
        return int(order[int(round(q * (len(order) - 1)))])

    all_pos = np.flatnonzero(y == 1)
    all_neg = np.flatnonzero(y == 0)
    return {
        "TP_high_risk": pick_q(tp_idx, 0.99, all_pos),
        "TN_low_risk": pick_q(tn_idx, 0.05, all_neg),
        "FP_false_alarm": pick_q(fp_idx, 0.98, all_neg),
        "FN_missed_delay": pick_q(fn_idx, 0.05, all_pos),
    }


class TabularLimeWrapper:
    """Адаптер для LimeTabularExplainer поверх моделей с нативными категориями и пропусками.

    Явно решает ограничение LIME из лекции (разд. 4.2): табличный LIME не умеет
    работать с NaN и строковыми категориями напрямую, поэтому перед подачей в LIME
    пропуски заполняются медианой train, а категории кодируются целыми индексами
    с обратным преобразованием при вызове predict_proba.
    """

    def __init__(
        self,
        X_train_bg: pd.DataFrame,
        cat_cols: list[str],
        num_cols: list[str],
        *,
        seed: int = 42,
    ):
        self.cols = list(X_train_bg.columns)
        self.cat_cols = list(cat_cols)
        self.num_cols = list(num_cols)
        self.cat_indices = [self.cols.index(c) for c in self.cat_cols]
        self.medians = {
            c: float(X_train_bg[c].median()) if pd.notna(X_train_bg[c].median()) else 0.0
            for c in self.num_cols
        }
        self.categories: dict[str, pd.Index] = {}
        self.cat_names: dict[int, list[str]] = {}
        for c in self.cat_cols:
            if isinstance(X_train_bg[c].dtype, pd.CategoricalDtype):
                cats = X_train_bg[c].cat.categories
            else:
                cats = pd.Index(sorted(X_train_bg[c].astype(str).unique()))
            self.categories[c] = cats
            self.cat_names[self.cols.index(c)] = [str(v) for v in cats]

        X_num = self.encode(X_train_bg)
        self.explainer = LimeTabularExplainer(
            training_data=X_num,
            feature_names=self.cols,
            categorical_features=self.cat_indices,
            categorical_names=self.cat_names,
            class_names=["on_time", "late"],
            mode="classification",
            discretize_continuous=True,
            random_state=seed,
        )

    def encode(self, df: pd.DataFrame) -> np.ndarray:
        arr = np.empty((len(df), len(self.cols)), dtype=np.float64)
        for j, c in enumerate(self.cols):
            if c in self.categories:
                codes = pd.Categorical(df[c], categories=self.categories[c]).codes
                arr[:, j] = np.where(codes < 0, 0, codes)
            else:
                v = df[c].to_numpy(dtype=np.float64)
                arr[:, j] = np.where(np.isfinite(v), v, self.medians[c])
        return arr

    def decode(self, arr: np.ndarray) -> pd.DataFrame:
        data = {}
        for j, c in enumerate(self.cols):
            if c in self.categories:
                cats = self.categories[c]
                idx = np.clip(np.rint(arr[:, j]).astype(int), 0, len(cats) - 1)
                data[c] = pd.Categorical.from_codes(idx, categories=cats)
            else:
                data[c] = arr[:, j].astype(np.float32)
        return pd.DataFrame(data, columns=self.cols)

    def explain_instance(
        self,
        model,
        row_df: pd.DataFrame,
        *,
        num_features: int = 10,
        num_samples: int = 2000,
        kernel_width: float | None = None,
        seed: int | None = None,
    ) -> dict:
        """Объяснить одно наблюдение (1-строчный DataFrame) и вернуть веса + диагностику качества."""
        if seed is not None:
            self.explainer.random_state = np.random.RandomState(seed)
        if kernel_width is not None:
            self.explainer.base.kernel_fn = lambda d: np.sqrt(np.exp(-(d**2) / kernel_width**2))

        x_vec = self.encode(row_df)[0]

        def pred_fn(X_pert: np.ndarray) -> np.ndarray:
            return model.predict_proba(self.decode(X_pert))

        exp = self.explainer.explain_instance(
            x_vec,
            pred_fn,
            num_features=num_features,
            num_samples=num_samples,
            labels=(1,),
        )
        model_p = float(model.predict_proba(row_df)[0, 1])
        return {
            "weights": exp.as_list(label=1),
            "feature_weights": {
                self.cols[idx]: float(w) for idx, w in exp.as_map()[1]
            },
            "model_proba": model_p,
            "local_pred": float(exp.local_pred[0]),
            "r2_score": float(exp.score),
            "intercept": float(exp.intercept[1]),
        }

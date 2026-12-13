"""Анализ качества и ошибок модели по срезам (группам объектов и периодам), калибровка."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    f1_score,
    log_loss,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)


def find_best_f1_threshold(y_true, proba) -> dict[str, float]:
    """Подобрать порог классификации по максимуму F1 на заданной выборке (только validation).

    Использует precision_recall_curve; корректно выравнивает размеры массивов
    (len(precision) == len(recall) == len(thresholds) + 1) и защищается от деления на ноль.
    """
    y = np.asarray(y_true, dtype=int)
    p = np.asarray(proba, dtype=float)
    precision, recall, thresholds = precision_recall_curve(y, p)
    if len(thresholds) == 0:
        tm = threshold_metrics(y, p, 0.5)
        return {
            "threshold": 0.5,
            "precision": tm["precision"],
            "recall": tm["recall"],
            "f1": tm["f1"],
        }

    prec = precision[:-1]
    rec = recall[:-1]
    denom = prec + rec
    f1 = np.divide(2.0 * prec * rec, denom, out=np.zeros_like(denom, dtype=float), where=denom > 0)
    best_idx = int(np.argmax(f1))
    best_thr = float(thresholds[best_idx])
    return {
        "threshold": best_thr,
        "precision": float(prec[best_idx]),
        "recall": float(rec[best_idx]),
        "f1": float(f1[best_idx]),
    }


def threshold_metrics(y_true, proba, threshold: float) -> dict[str, float]:
    """Метрики бинарной классификации при фиксированном пороге."""
    y = np.asarray(y_true, dtype=int)
    p = np.asarray(proba, dtype=float)
    pred = (p >= threshold).astype(int)
    tp = int(((y == 1) & (pred == 1)).sum())
    fp = int(((y == 0) & (pred == 1)).sum())
    fn = int(((y == 1) & (pred == 0)).sum())
    tn = int(((y == 0) & (pred == 0)).sum())
    return {
        "precision": float(precision_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred, zero_division=0)),
        "f1": float(f1_score(y, pred, zero_division=0)),
        "fpr": float(fp / max(fp + tn, 1)),
        "fnr": float(fn / max(fn + tp, 1)),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
    }


def slice_metrics(
    y_true,
    proba,
    groups,
    *,
    threshold: float = 0.2237,
    min_count: int = 500,
) -> pd.DataFrame:
    """Метрики вероятностного и порогового качества в разрезе групп или периодов."""
    df = pd.DataFrame({
        "y": np.asarray(y_true, dtype=int),
        "p": np.clip(np.asarray(proba, dtype=float), 1e-7, 1 - 1e-7),
        "group": np.asarray(groups),
    })
    rows = []
    for g, sub in df.groupby("group", observed=True):
        n = len(sub)
        if n < min_count:
            continue
        y, p = sub["y"].to_numpy(), sub["p"].to_numpy()
        both_classes = (y.min() != y.max())
        tm = threshold_metrics(y, p, threshold)
        rows.append({
            "group": g,
            "n": n,
            "late_rate": float(y.mean()),
            "mean_pred": float(p.mean()),
            "pred_bias": float(p.mean() - y.mean()),
            "roc_auc": float(roc_auc_score(y, p)) if both_classes else np.nan,
            "pr_auc": float(average_precision_score(y, p)) if both_classes else np.nan,
            "logloss": float(log_loss(y, p, labels=[0, 1])),
            "brier": float(brier_score_loss(y, p)),
            "precision": tm["precision"],
            "recall": tm["recall"],
            "f1": tm["f1"],
            "fpr": tm["fpr"],
            "fnr": tm["fnr"],
        })
    return pd.DataFrame(rows)


def calibration_summary(y_true, proba, n_bins: int = 10) -> tuple[pd.DataFrame, float]:
    """Таблица калибровки (reliability bins) и Expected Calibration Error (ECE)."""
    y = np.asarray(y_true, dtype=float)
    p = np.clip(np.asarray(proba, dtype=float), 1e-7, 1 - 1e-7)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    bin_idx = np.clip(np.digitize(p, edges) - 1, 0, n_bins - 1)
    rows = []
    ece = 0.0
    n_total = len(y)
    for b in range(n_bins):
        mask = bin_idx == b
        cnt = int(mask.sum())
        if cnt == 0:
            continue
        mp = float(p[mask].mean())
        my = float(y[mask].mean())
        ece += (cnt / n_total) * abs(mp - my)
        rows.append({
            "bin": b,
            "bin_low": edges[b],
            "bin_high": edges[b + 1],
            "count": cnt,
            "mean_pred": mp,
            "actual_rate": my,
            "gap": mp - my,
        })
    return pd.DataFrame(rows), float(ece)


DELAY_CAUSES = [
    "Delay_Carrier",
    "Delay_Weather",
    "Delay_NAS",
    "Delay_Security",
    "Delay_LastAircraft",
]


def delay_cause_error_profile(
    flights_sub: pd.DataFrame,
    y_true,
    proba,
    threshold: float = 0.2237,
) -> pd.DataFrame:
    """Сравнение структуры причин опозданий для TP (поймали) и FN (пропустили).

    Колонки Delay_* используются строго post-hoc для анализа ошибок, никогда не как признаки.
    """
    y = np.asarray(y_true, dtype=int)
    pred = (np.asarray(proba, dtype=float) >= threshold).astype(int)
    tp_mask = (y == 1) & (pred == 1)
    fn_mask = (y == 1) & (pred == 0)

    avail = [c for c in DELAY_CAUSES if c in flights_sub.columns]
    rows = []
    for c in avail:
        vals = flights_sub[c].fillna(0).to_numpy(dtype=float)
        rows.append({
            "cause": c,
            "tp_share_nonzero": float((vals[tp_mask] > 0).mean()) if tp_mask.any() else np.nan,
            "fn_share_nonzero": float((vals[fn_mask] > 0).mean()) if fn_mask.any() else np.nan,
            "tp_mean_min": float(vals[tp_mask].mean()) if tp_mask.any() else np.nan,
            "fn_mean_min": float(vals[fn_mask].mean()) if fn_mask.any() else np.nan,
            "recall_when_dominant": float(
                pred[(y == 1) & (vals > 0)].mean()
            ) if ((y == 1) & (vals > 0)).any() else np.nan,
        })
    return pd.DataFrame(rows)

"""Диагностика сдвига данных: PSI/KS, adversarial validation и SHAP-вклад в log-loss."""

from __future__ import annotations

import lightgbm as lgb
import numpy as np
import pandas as pd
import shap
from scipy.stats import ks_2samp
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold


def psi_numeric(ref: np.ndarray, cur: np.ndarray, n_bins: int = 10, eps: float = 1e-6) -> float:
    """Population Stability Index (PSI) по квантильным бинам опорной выборки."""
    ref = np.asarray(ref, dtype=float)
    cur = np.asarray(cur, dtype=float)
    ref = ref[np.isfinite(ref)]
    cur = cur[np.isfinite(cur)]
    if len(ref) == 0 or len(cur) == 0:
        return np.nan
    qs = np.linspace(0.0, 1.0, n_bins + 1)
    edges = np.unique(np.quantile(ref, qs))
    if len(edges) < 3:
        return 0.0
    edges[0] = -np.inf
    edges[-1] = np.inf
    ref_counts, _ = np.histogram(ref, bins=edges)
    cur_counts, _ = np.histogram(cur, bins=edges)
    ref_p = np.clip(ref_counts / len(ref), eps, 1.0)
    cur_p = np.clip(cur_counts / len(cur), eps, 1.0)
    return float(np.sum((cur_p - ref_p) * np.log(cur_p / ref_p)))


def feature_drift_table(
    X_ref: pd.DataFrame,
    X_cur: pd.DataFrame,
    num_cols: list[str],
    *,
    max_rows: int = 200_000,
    seed: int = 42,
) -> pd.DataFrame:
    """Сравнение распределений числовых признаков между двумя периодами (PSI, KS, сдвиг среднего)."""
    rng = np.random.default_rng(seed)
    if len(X_ref) > max_rows:
        X_ref = X_ref.iloc[rng.choice(len(X_ref), size=max_rows, replace=False)]
    if len(X_cur) > max_rows:
        X_cur = X_cur.iloc[rng.choice(len(X_cur), size=max_rows, replace=False)]

    rows = []
    for c in num_cols:
        r = X_ref[c].to_numpy(dtype=float)
        u = X_cur[c].to_numpy(dtype=float)
        r_ok = r[np.isfinite(r)]
        u_ok = u[np.isfinite(u)]
        if len(r_ok) < 10 or len(u_ok) < 10:
            continue
        ks = float(ks_2samp(r_ok, u_ok).statistic)
        psi = psi_numeric(r_ok, u_ok)
        r_mean, u_mean = float(r_ok.mean()), float(u_ok.mean())
        r_std = float(r_ok.std()) + 1e-9
        rows.append({
            "feature": c,
            "psi": psi,
            "ks": ks,
            "ref_mean": r_mean,
            "cur_mean": u_mean,
            "z_shift": (u_mean - r_mean) / r_std,
            "ref_nan_rate": float(np.isnan(r).mean()),
            "cur_nan_rate": float(np.isnan(u).mean()),
        })
    return pd.DataFrame(rows).sort_values("psi", ascending=False).reset_index(drop=True)


def adversarial_validation(
    X_ref: pd.DataFrame,
    X_cur: pd.DataFrame,
    *,
    exclude_cols: list[str] | None = None,
    n_sample: int = 80_000,
    seed: int = 42,
) -> tuple[float, pd.DataFrame]:
    """Adversarial validation (лекция, разд. 7.2): отличить старый период от нового.

    Возвращает 3-fold CV ROC-AUC и таблицу топ-признаков, по которым периоды различаются.
    """
    rng = np.random.default_rng(seed)
    cols = [c for c in X_ref.columns if c not in set(exclude_cols or [])]
    n_r = min(n_sample, len(X_ref))
    n_c = min(n_sample, len(X_cur))
    Xr = X_ref[cols].iloc[rng.choice(len(X_ref), size=n_r, replace=False)]
    Xc = X_cur[cols].iloc[rng.choice(len(X_cur), size=n_c, replace=False)]

    X = pd.concat([Xr, Xc], axis=0, ignore_index=True)
    y = np.concatenate([np.zeros(n_r, dtype=int), np.ones(n_c, dtype=int)])

    skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=seed)
    oof = np.zeros(len(y), dtype=float)
    gains = np.zeros(len(cols), dtype=float)

    for tr, va in skf.split(X, y):
        clf = lgb.LGBMClassifier(
            n_estimators=200,
            learning_rate=0.08,
            num_leaves=31,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=seed,
            n_jobs=-1,
            verbose=-1,
        )
        clf.fit(X.iloc[tr], y[tr])
        oof[va] = clf.predict_proba(X.iloc[va])[:, 1]
        gains += clf.booster_.feature_importance(importance_type="gain") / 3.0

    auc = float(roc_auc_score(y, oof))
    imp = (
        pd.DataFrame({"feature": cols, "gain": gains})
        .sort_values("gain", ascending=False)
        .reset_index(drop=True)
    )
    imp["gain_share"] = imp["gain"] / max(imp["gain"].sum(), 1e-9)
    return auc, imp


def shap_loss_over_time(
    model,
    X_df: pd.DataFrame,
    y_arr: np.ndarray,
    dates: pd.Series,
    X_bg: pd.DataFrame | None = None,
    *,
    n_sample: int = 8_000,
    freq: str = "W",
    seed: int = 42,
) -> tuple[pd.DataFrame, np.ndarray]:
    """SHAP-вклад каждого признака в пообъектный log-loss по времени (Lundberg et al., 2019; лекция разд. 7.1).

    Использует точное аддитивное разложение приращения функции потерь через TreeSHAP в log-odds:
        phi_loss_j(x, y) = [(L(y, f(x)) - L(y, phi_0)) / (f(x) - phi_0)] * phi_j(x),
    где L(y, phi_0) + sum_j phi_loss_j(x, y) == L(y, f(x)) с машинной точностью,
    при этом сохраняется нативная поддержка категориальных признаков LightGBM.

    Положительные значения увеличивают ошибку (log-loss) относительно фоновой ошибки,
    отрицательные — снижают её.
    """
    rng = np.random.default_rng(seed)
    if len(X_df) > n_sample:
        idx = np.sort(rng.choice(len(X_df), size=n_sample, replace=False))
        Xs = X_df.iloc[idx]
        ys = np.asarray(y_arr, dtype=float)[idx]
        ds = pd.to_datetime(dates.iloc[idx]).reset_index(drop=True)
    else:
        Xs = X_df
        ys = np.asarray(y_arr, dtype=float)
        ds = pd.to_datetime(dates).reset_index(drop=True)

    explainer = shap.TreeExplainer(model)
    sv = explainer.shap_values(Xs)
    ev = explainer.expected_value
    if isinstance(sv, list):
        sv = sv[1]
        ev = ev[1] if isinstance(ev, (list, np.ndarray)) else ev
    sv = np.asarray(sv, dtype=float)
    if sv.ndim == 3:
        sv = sv[:, :, 1]
    if isinstance(ev, (list, np.ndarray)):
        ev = float(ev[1] if len(ev) > 1 else ev[0])
    phi0 = float(ev)

    # Логистическая функция потерь L(y, z) = log(1 + exp(z)) - y * z
    fx = phi0 + sv.sum(axis=1)
    loss_fx = np.logaddexp(0.0, fx) - ys * fx
    loss_0 = np.logaddexp(0.0, phi0) - ys * phi0
    delta_f = fx - phi0
    p0 = 1.0 / (1.0 + np.exp(-phi0))
    scale = np.where(
        np.abs(delta_f) > 1e-8,
        (loss_fx - loss_0) / np.where(np.abs(delta_f) > 1e-8, delta_f, 1.0),
        p0 - ys,
    )
    sv_loss = sv * scale[:, None]

    df_sv = pd.DataFrame(sv_loss, columns=list(X_df.columns))
    df_sv["period"] = ds.dt.to_period(freq).dt.start_time
    grouped = df_sv.groupby("period").mean()
    return grouped, sv_loss

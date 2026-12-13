import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier

from cu_ml_project_w11.evaluation.drift import adversarial_validation, feature_drift_table, psi_numeric
from cu_ml_project_w11.evaluation.interpretation import TabularLimeWrapper, compute_lgbm_shap, select_case_studies
from cu_ml_project_w11.evaluation.slices import (
    calibration_summary,
    delay_cause_error_profile,
    find_best_f1_threshold,
    slice_metrics,
    threshold_metrics,
)


def test_find_best_f1_threshold():
    rng = np.random.default_rng(123)
    y = rng.integers(0, 2, size=1000)
    p = np.clip(0.25 + 0.5 * y + rng.normal(0, 0.15, size=1000), 0.01, 0.99)
    best = find_best_f1_threshold(y, p)
    assert 0.0 < best["threshold"] < 1.0
    tm = threshold_metrics(y, p, best["threshold"])
    assert np.isclose(best["f1"], tm["f1"], atol=1e-9)
    assert np.isclose(best["precision"], tm["precision"], atol=1e-9)
    assert np.isclose(best["recall"], tm["recall"], atol=1e-9)
    # Проверяем, что найденный F1 не хуже F1 на стандартных порогах
    for thr in (0.2, 0.5, 0.8):
        assert best["f1"] >= threshold_metrics(y, p, thr)["f1"] - 1e-9


def test_find_best_f1_threshold_all_zeros():
    y = np.zeros(50, dtype=int)
    p = np.linspace(0.01, 0.99, 50)
    best = find_best_f1_threshold(y, p)
    assert best["f1"] == 0.0
    assert np.isfinite(best["threshold"])


def test_slice_metrics_and_calibration():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, size=2000)
    p = np.clip(0.3 + 0.4 * y + rng.normal(0, 0.15, size=2000), 0.01, 0.99)
    groups = np.where(np.arange(2000) < 1000, "A", "B")

    tbl = slice_metrics(y, p, groups, threshold=0.5, min_count=100)
    assert set(tbl["group"]) == {"A", "B"}
    assert (tbl["roc_auc"] > 0.8).all()

    cal, ece = calibration_summary(y, p, n_bins=5)
    assert len(cal) >= 2
    assert 0.0 <= ece <= 1.0


def test_delay_cause_error_profile():
    flights = pd.DataFrame({
        "Delay_Carrier": [20, 0, 30, 0],
        "Delay_Weather": [0, 25, 0, 0],
        "Delay_NAS": [0, 0, 0, 0],
        "Delay_Security": [0, 0, 0, 0],
        "Delay_LastAircraft": [0, 0, 0, 0],
    })
    y = np.array([1, 1, 1, 0])
    p = np.array([0.8, 0.1, 0.7, 0.1])
    prof = delay_cause_error_profile(flights, y, p, threshold=0.5)
    assert len(prof) == 5
    weather_row = prof.loc[prof["cause"] == "Delay_Weather"].iloc[0]
    assert weather_row["fn_share_nonzero"] == 1.0
    assert weather_row["tp_share_nonzero"] == 0.0


def test_drift_metrics_and_adversarial():
    rng = np.random.default_rng(42)
    X_ref = pd.DataFrame({
        "stable": rng.normal(0, 1, 1000),
        "shifted": rng.normal(0, 1, 1000),
    })
    X_cur = pd.DataFrame({
        "stable": rng.normal(0, 1, 1000),
        "shifted": rng.normal(2.5, 1, 1000),
    })
    assert psi_numeric(X_ref["stable"], X_cur["stable"]) < 0.1
    assert psi_numeric(X_ref["shifted"], X_cur["shifted"]) > 0.5

    dt = feature_drift_table(X_ref, X_cur, ["stable", "shifted"])
    assert dt.iloc[0]["feature"] == "shifted"

    auc, imp = adversarial_validation(X_ref, X_cur, n_sample=500, seed=42)
    assert auc > 0.9
    assert imp.iloc[0]["feature"] == "shifted"


def test_shap_lime_and_cases():
    rng = np.random.default_rng(7)
    n = 400
    X = pd.DataFrame({
        "cat": pd.Categorical(rng.choice(["AA", "DL", "UA"], size=n)),
        "x1": rng.normal(0, 1, n).astype(np.float32),
        "x2": rng.normal(0, 1, n).astype(np.float32),
    })
    X.loc[0, "x1"] = np.nan
    y = (((X["x1"].fillna(0) + rng.normal(0, 0.8, n)) > 0.2) | (X["cat"] == "AA")).astype(int).to_numpy()
    m = LGBMClassifier(n_estimators=20, max_depth=3, random_state=7, verbose=-1)
    m.fit(X, y)
    p = m.predict_proba(X)[:, 1]

    sv, ev = compute_lgbm_shap(m, X.iloc[:20])
    assert sv.shape == (20, 3)
    assert np.isfinite(ev)

    cases = select_case_studies(y, p, threshold=0.5)
    assert set(cases) == {"TP_high_risk", "TN_low_risk", "FP_false_alarm", "FN_missed_delay"}

    lime_wrap = TabularLimeWrapper(X, cat_cols=["cat"], num_cols=["x1", "x2"], seed=42)
    res = lime_wrap.explain_instance(m, X.iloc[[0]], num_features=3, num_samples=200)
    assert len(res["weights"]) == 3
    assert 0.0 <= res["model_proba"] <= 1.0

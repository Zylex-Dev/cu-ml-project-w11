import json

from cu_ml_project_w11.evaluation.log import log_experiment, read_log
from cu_ml_project_w11.evaluation.metrics import evaluate


def test_evaluate_perfect():
    m = evaluate([0, 1, 0, 1], [0.1, 0.9, 0.2, 0.8])
    assert m["roc_auc"] == 1.0
    assert set(m) == {"roc_auc", "pr_auc", "logloss", "brier"}


def test_log_appends_rows(tmp_path):
    path = tmp_path / "log.csv"
    for i in range(2):
        log_experiment(f"exp{i}", "baseline", "logreg", ["a", "b"], {"C": 1.0, "i": i},
                       {"roc_auc": 0.6, "pr_auc": 0.3, "logloss": 0.5, "brier": 0.15}, path=path)
    log = read_log(path)
    assert len(log) == 2
    assert json.loads(log.params.iloc[1]) == {"C": 1.0, "i": 1}
    assert log.n_features.iloc[0] == 2

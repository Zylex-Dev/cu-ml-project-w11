"""Журнал экспериментов: одна строка = один эксперимент (reports/experiments)."""

import csv
import json
from datetime import datetime
from pathlib import Path

import pandas as pd

from cu_ml_project_w11.paths import EXPERIMENTS_DIR

DEFAULT_LOG = EXPERIMENTS_DIR / "stage3_experiments.csv"
COLUMNS = ["timestamp", "name", "step", "model", "n_features", "features", "params",
           "roc_auc", "pr_auc", "logloss", "brier", "notes"]


def log_experiment(name: str, step: str, model: str, features: list[str], params: dict, metrics: dict,
                   notes: str = "", path: Path = DEFAULT_LOG) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    new = not path.exists()
    row = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "name": name, "step": step, "model": model,
        "n_features": len(features), "features": "|".join(features),
        "params": json.dumps(params, default=str, sort_keys=True),
        **{k: round(float(metrics[k]), 5) for k in ("roc_auc", "pr_auc", "logloss", "brier")},
        "notes": notes,
    }
    with path.open("a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS)
        if new:
            w.writeheader()
        w.writerow(row)


def read_log(path: Path = DEFAULT_LOG) -> pd.DataFrame:
    return pd.read_csv(path)

"""Временное разбиение: train янв–авг, val сен–окт, test ноя–дек 2023."""

import pandas as pd

SPLITS: dict[str, tuple[str, str]] = {
    "train": ("2023-01-01", "2023-08-31"),
    "val": ("2023-09-01", "2023-10-31"),
    "test": ("2023-11-01", "2023-12-31"),
}

# (train_start, train_end, val_start, val_end) — проверка устойчивости, test не затрагивают
ROLLING_FOLDS: list[tuple[str, str, str, str]] = [
    ("2023-01-01", "2023-05-31", "2023-06-01", "2023-06-30"),
    ("2023-01-01", "2023-07-31", "2023-08-01", "2023-08-31"),
]


def assign_split(dates: pd.Series) -> pd.Series:
    dates = pd.to_datetime(dates)
    out = pd.Series(pd.NA, index=dates.index, dtype="object")
    for name, (start, end) in SPLITS.items():
        out[(dates >= start) & (dates <= end)] = name
    return out


def get_split(df: pd.DataFrame, name: str, date_col: str = "FlightDate", allow_test: bool = False) -> pd.DataFrame:
    if name == "test" and not allow_test:
        raise PermissionError("Тест (ноябрь–декабрь) используется только для итоговой оценки: allow_test=True")
    return df[assign_split(df[date_col]) == name]

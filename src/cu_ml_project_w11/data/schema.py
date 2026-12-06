"""Какие колонки нельзя подавать в модель: они известны только после вылета."""

from collections.abc import Iterable

import pandas as pd

FORBIDDEN_COLUMNS: frozenset[str] = frozenset({
    "Dep_Delay", "Dep_Delay_Tag", "Dep_Delay_Type",
    "Arr_Delay", "Arr_Delay_Type",
    "Delay_Carrier", "Delay_Weather", "Delay_NAS", "Delay_Security", "Delay_LastAircraft",
    "Flight_Duration",  # фактическая длительность полёта
    "late",
    "Cancelled", "Diverted",
})

# Допускаются только явным разрешением: вероятно, построены по фактическому времени вылета.
SUSPECT_COLUMNS: frozenset[str] = frozenset({"DepTime_label"})


def assert_no_forbidden(X: pd.DataFrame, allow: Iterable[str] = ()) -> None:
    bad = (set(X.columns) & (FORBIDDEN_COLUMNS | SUSPECT_COLUMNS)) - set(allow)
    if bad:
        raise ValueError(f"Запрещённые колонки в X: {sorted(bad)}")

"""Исторические признаки (G3): статистика задержек по ключу за прошлые календарные дни.

Признак рейса дня D считается по дням [D - lag - w + 1, D - lag], т.е. строго до D при lag >= 1.
Окна считаются по календарю: дни без рейсов дают нули, а не «пропадают».
"""

from collections.abc import Sequence

import numpy as np
import pandas as pd

HISTORY_KEYS: dict[str, list[str]] = {
    "dep": ["Dep_Airport"],
    "arr": ["Arr_Airport"],
    "airline": ["Airline"],
    "route": ["Dep_Airport", "Arr_Airport"],
    "tail": ["Tail_Number"],
    "airline_dep": ["Airline", "Dep_Airport"],
}

_CAUSES = ["Delay_Carrier", "Delay_Weather", "Delay_NAS", "Delay_Security", "Delay_LastAircraft"]
_STATS = ["n", "n_late", "sum_arr_delay", "min_weather", "min_nas", "min_carrier",
          "min_last_aircraft", "min_total", "n_cancelled"]


def _per_flight_stats(flights: pd.DataFrame, cancelled: pd.DataFrame | None) -> pd.DataFrame:
    """Строка = рейс (выполненный или отменённый) с вкладом в дневные суммы."""
    f = pd.DataFrame({
        "n": 1,
        "n_late": flights["late"].astype(np.int64),
        "sum_arr_delay": flights["Arr_Delay"].astype(float),
        "min_weather": flights["Delay_Weather"].astype(float),
        "min_nas": flights["Delay_NAS"].astype(float),
        "min_carrier": flights["Delay_Carrier"].astype(float),
        "min_last_aircraft": flights["Delay_LastAircraft"].astype(float),
        "min_total": flights[_CAUSES].sum(axis=1).astype(float),
        "n_cancelled": 0,
    }, index=flights.index)
    if cancelled is None or cancelled.empty:
        return f
    c = pd.DataFrame(0.0, index=range(len(cancelled)), columns=_STATS)
    c["n_cancelled"] = (cancelled["Cancelled"].to_numpy() == 1).astype(float)
    return pd.concat([f, c], ignore_index=True)


def _key_codes(frames: list[pd.DataFrame], keys: list[str]) -> list[np.ndarray]:
    """Общие целые коды ключа для нескольких таблиц."""
    parts = []
    for k in keys:
        cats = pd.Index(pd.unique(np.concatenate([fr[k].astype(str).to_numpy() for fr in frames])))
        parts.append([cats.get_indexer(fr[k].astype(str)) for fr in frames])
    combo = [np.zeros(len(fr), dtype=np.int64) for fr in frames]
    for j, k in enumerate(keys):
        size = int(max(p.max(initial=-1) for p in parts[j])) + 1
        combo = [c * size + parts[j][i] for i, c in enumerate(combo)]
    _, inv = np.unique(np.concatenate(combo), return_inverse=True)
    out, pos = [], 0
    for fr in frames:
        out.append(inv[pos:pos + len(fr)])
        pos += len(fr)
    return out


def daily_stats(flights: pd.DataFrame, keys: list[str], cancelled: pd.DataFrame | None = None) -> pd.DataFrame:
    """Одна строка на (keys, FlightDate) с суммами за день."""
    frames = [flights] + ([cancelled] if cancelled is not None and not cancelled.empty else [])
    stats = _per_flight_stats(flights, cancelled)
    meta = pd.concat([fr[keys + ["FlightDate"]].astype({k: str for k in keys}) for fr in frames],
                     ignore_index=True)
    stats.index = meta.index
    return pd.concat([meta, stats], axis=1).groupby(keys + ["FlightDate"], observed=True)[_STATS].sum().reset_index()


def history_features(flights: pd.DataFrame, keys: list[str], prefix: str,
                     windows: Sequence[int] = (1, 7, 28), lag_days: int = 1, prior: float = 0.2,
                     m: float = 20.0, cancelled: pd.DataFrame | None = None) -> pd.DataFrame:
    if lag_days < 1:
        raise ValueError("lag_days >= 1, иначе признак видит таргет дня D")
    has_c = cancelled is not None and not cancelled.empty
    frames = [flights] + ([cancelled] if has_c else [])
    codes = _key_codes(frames, keys)
    all_dates = pd.concat([fr["FlightDate"] for fr in frames], ignore_index=True)
    d0 = all_dates.min()
    day = ((all_dates - d0).dt.days).to_numpy()
    n_keys, n_days = int(max(c.max() for c in codes)) + 1, int(day.max()) + 1
    key = np.concatenate(codes)

    stats = _per_flight_stats(flights, cancelled if has_c else None)
    # кумулятивные суммы по календарю: cs[:, t] = сумма за дни < t
    cs = {}
    flat = key * n_days + day
    for s in _STATS:
        grid = np.bincount(flat, weights=stats[s].to_numpy(dtype=float), minlength=n_keys * n_days)
        grid = grid.reshape(n_keys, n_days)
        cs[s] = np.concatenate([np.zeros((n_keys, 1)), grid.cumsum(axis=1)], axis=1)

    fk = codes[0]
    fd = ((flights["FlightDate"] - d0).dt.days).to_numpy()
    end = np.clip(fd - lag_days + 1, 0, n_days)  # исключительная правая граница окна

    def wsum(s, w):
        start = np.clip(end - w, 0, n_days)
        return cs[s][fk, end] - cs[s][fk, start]

    out = {}
    for w in windows:
        n, late, delay = wsum("n", w), wsum("n_late", w), wsum("sum_arr_delay", w)
        out[f"{prefix}_late_rate_{w}d"] = (late + m * prior) / (n + m)
        out[f"{prefix}_n_{w}d"] = n
        with np.errstate(invalid="ignore", divide="ignore"):
            out[f"{prefix}_mean_delay_{w}d"] = np.where(n > 0, delay / np.maximum(n, 1), np.nan)
    w = 28
    tot, n, nc = wsum("min_total", w), wsum("n", w), wsum("n_cancelled", w)
    with np.errstate(invalid="ignore", divide="ignore"):
        out[f"{prefix}_weather_share_{w}d"] = np.where(tot > 0, wsum("min_weather", w) / np.maximum(tot, 1), 0.0)
        out[f"{prefix}_nas_share_{w}d"] = np.where(tot > 0, wsum("min_nas", w) / np.maximum(tot, 1), 0.0)
        out[f"{prefix}_cancel_rate_{w}d"] = np.where(n + nc > 0, nc / np.maximum(n + nc, 1), 0.0)
    return pd.DataFrame(out, index=flights.index).astype(np.float32)

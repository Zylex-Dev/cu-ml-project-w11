"""Календарные признаки (G1): праздники США и положение в году."""

import numpy as np
import pandas as pd
from pandas.tseries.holiday import USFederalHolidayCalendar

_CAP = 30
_HOLIDAYS = USFederalHolidayCalendar().holidays("2022-12-01", "2024-01-31").to_numpy()


def calendar_features(dates: pd.Series) -> pd.DataFrame:
    d = pd.to_datetime(dates)
    v = d.to_numpy().astype("datetime64[D]")
    hol = _HOLIDAYS.astype("datetime64[D]")
    nxt = np.searchsorted(hol, v, side="left")
    prv = np.searchsorted(hol, v, side="right") - 1
    to_h = (hol[np.clip(nxt, 0, len(hol) - 1)] - v).astype(int)
    from_h = (v - hol[np.clip(prv, 0, len(hol) - 1)]).astype(int)
    return pd.DataFrame({
        "month": d.dt.month.to_numpy(),
        "dow": d.dt.day_of_week.to_numpy(),
        "doy": d.dt.day_of_year.to_numpy(),
        "week": d.dt.isocalendar().week.to_numpy().astype(int),
        "is_holiday": np.isin(v, hol).astype(int),
        "days_to_holiday": np.clip(to_h, 0, _CAP),
        "days_from_holiday": np.clip(from_h, 0, _CAP),
    }, index=dates.index).astype(np.float32)

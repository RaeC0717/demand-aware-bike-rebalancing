"""One calendar day of internal requests, stored without pandas."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date

import numpy as np


@dataclass
class DayEvents:
    date: date
    is_weekday: bool
    start_ns: np.ndarray
    return_ns: np.ndarray
    origin: np.ndarray
    dest: np.ndarray
    ride_id: np.ndarray

    @property
    def n_requests(self) -> int:
        return int(len(self.start_ns))


def empty_day(day: date, is_weekday: bool) -> DayEvents:
    return DayEvents(
        date=day,
        is_weekday=is_weekday,
        start_ns=np.zeros(0, dtype=np.int64),
        return_ns=np.zeros(0, dtype=np.int64),
        origin=np.zeros(0, dtype=np.int16),
        dest=np.zeros(0, dtype=np.int16),
        ride_id=np.zeros(0, dtype=object),
    )

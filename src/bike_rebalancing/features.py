"""Observation layout shared by the environment and the policies.

Base features, in order:
    sin(clock), cos(clock), remaining-step fraction, weekday flag,
    per-station inventory / capacity, in-transit bikes / total docks,
    remaining budget / daily budget.

Demand-aware features append, for each station in canonical order,
the training-set mean departures and arrivals in the next two half-hour
bins. A bin that would extend past 22:00 is zero.
"""

from __future__ import annotations

import numpy as np

SIN = 0
COS = 1
REMAINING = 2
WEEKDAY = 3


def base_dim(n_stations: int) -> int:
    return 6 + n_stations


def obs_dim(n_stations: int, include_forecast: bool) -> int:
    return base_dim(n_stations) + (4 * n_stations if include_forecast else 0)


def inv_slice(n_stations: int) -> slice:
    return slice(4, 4 + n_stations)


def transit_index(n_stations: int) -> int:
    return 4 + n_stations


def budget_index(n_stations: int) -> int:
    return 5 + n_stations


def forecast_offset(n_stations: int) -> int:
    return 6 + n_stations


def slot_pair(
    dep: np.ndarray,
    arr: np.ndarray,
    is_weekday: bool,
    step: int,
    n_steps: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return (dep1, arr1, dep2, arr2) for the next two service bins."""
    row = 0 if is_weekday else 1
    dep1 = np.asarray(dep[row, :, step], dtype=np.float64).copy()
    arr1 = np.asarray(arr[row, :, step], dtype=np.float64).copy()
    if step + 1 < n_steps:
        dep2 = np.asarray(dep[row, :, step + 1], dtype=np.float64).copy()
        arr2 = np.asarray(arr[row, :, step + 1], dtype=np.float64).copy()
    else:
        dep2 = np.zeros(dep.shape[1], dtype=np.float64)
        arr2 = np.zeros(arr.shape[1], dtype=np.float64)
    return dep1, arr1, dep2, arr2


def pack_forecast(
    dep: np.ndarray,
    arr: np.ndarray,
    is_weekday: bool,
    step: int,
    n_steps: int,
) -> np.ndarray:
    dep1, arr1, dep2, arr2 = slot_pair(dep, arr, is_weekday, step, n_steps)
    n_stations = dep1.shape[0]
    packed = np.empty(4 * n_stations, dtype=np.float64)
    for station in range(n_stations):
        base = 4 * station
        packed[base] = dep1[station]
        packed[base + 1] = arr1[station]
        packed[base + 2] = dep2[station]
        packed[base + 3] = arr2[station]
    return packed


def inventory_from_obs(obs: np.ndarray, n_stations: int, capacity: int) -> np.ndarray:
    ratios = np.asarray(obs[inv_slice(n_stations)], dtype=np.float64)
    return np.rint(ratios * capacity).astype(np.int64)


def budget_from_obs(obs: np.ndarray, n_stations: int, budget_max: int) -> int:
    return int(np.rint(float(obs[budget_index(n_stations)]) * budget_max))


def step_from_obs(obs: np.ndarray, n_steps: int) -> int:
    remaining = int(np.rint(float(obs[REMAINING]) * n_steps))
    return n_steps - remaining


def weekday_from_obs(obs: np.ndarray) -> bool:
    return bool(float(obs[WEEKDAY]) >= 0.5)


def build_actions(n_stations: int) -> list[tuple[int, int]]:
    """Action 0 is hold. The rest are directed pairs in station-index order."""
    actions = [(-1, -1)]
    for origin in range(n_stations):
        for dest in range(n_stations):
            if origin != dest:
                actions.append((origin, dest))
    return actions


def move_quantity(inv_origin: int, free_dest: int, budget: int, batch: int) -> int:
    return int(min(batch, inv_origin, free_dest, budget))

"""Hand-built days for unit tests. These are not official trip records."""

from __future__ import annotations

from datetime import date

import numpy as np

from bike_rebalancing.constants import NS
from bike_rebalancing.episodes import DayEvents

TUESDAY = date(2025, 5, 6)


def clock(hour: int, minute: int = 0, second: int = 0) -> int:
    return ((hour * 3600 + minute * 60 + second) * NS)


def make_day(trips: list[tuple], day: date = TUESDAY, weekday: bool | None = None) -> DayEvents:
    """trips are (ride_id, hour, minute, origin, dest, duration_seconds)."""
    rows = []
    for ride_id, hour, minute, origin, dest, duration in trips:
        start = clock(hour, minute)
        rows.append((start, start + int(duration) * NS, int(origin), int(dest), str(ride_id)))
    rows.sort(key=lambda item: (item[0], item[4]))
    if weekday is None:
        weekday = day.weekday() < 5
    if not rows:
        return DayEvents(
            date=day,
            is_weekday=weekday,
            start_ns=np.zeros(0, dtype=np.int64),
            return_ns=np.zeros(0, dtype=np.int64),
            origin=np.zeros(0, dtype=np.int16),
            dest=np.zeros(0, dtype=np.int16),
            ride_id=np.zeros(0, dtype=object),
        )
    return DayEvents(
        date=day,
        is_weekday=weekday,
        start_ns=np.array([row[0] for row in rows], dtype=np.int64),
        return_ns=np.array([row[1] for row in rows], dtype=np.int64),
        origin=np.array([row[2] for row in rows], dtype=np.int16),
        dest=np.array([row[3] for row in rows], dtype=np.int16),
        ride_id=np.array([row[4] for row in rows], dtype=object),
    )


class Scripted:
    def __init__(self, actions: list[int]) -> None:
        self.actions = list(actions)
        self.i = 0

    def act(self, obs, mask) -> int:
        action = self.actions[self.i]
        self.i += 1
        if not mask[action]:
            raise AssertionError(f"Scripted action {action} is illegal at step {self.i - 1}.")
        return action


def zeros_forecast(n_stations: int) -> tuple[np.ndarray, np.ndarray]:
    return np.zeros((2, n_stations, 32)), np.zeros((2, n_stations, 32))


def make_env(n_stations: int = 2, capacity: int = 2, initial: int = 1, budget: int = 4, **kwargs):
    from bike_rebalancing.env import BikeEnv

    dep, arr = zeros_forecast(n_stations)
    dist = np.zeros((n_stations, n_stations))
    for i in range(n_stations):
        for j in range(n_stations):
            dist[i, j] = abs(i - j)
    return BikeEnv(
        station_ids=[f"S{i}" for i in range(n_stations)],
        dist_km=dist,
        forecast_dep=dep,
        forecast_arr=arr,
        capacity=capacity,
        initial_bikes=initial,
        daily_budget=budget,
        move_batch=kwargs.get("move_batch", 2),
        move_penalty=kwargs.get("move_penalty", 0.1),
        include_forecast=kwargs.get("include_forecast", False),
    )


def rollout(env, day, policy, initial=None):
    obs, mask = env.reset(day, initial=initial)
    infos = []
    done = False
    while not done:
        action = int(policy.act(obs, mask))
        obs, reward, done, info, mask = env.step(action)
        infos.append(info)
    return infos

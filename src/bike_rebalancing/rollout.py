"""Roll one policy through the historical episodes."""

from __future__ import annotations

import numpy as np

from bike_rebalancing.config import Config
from bike_rebalancing.env import BikeEnv
from bike_rebalancing.study import Study


def make_env(
    study: Study,
    cfg: Config,
    include_forecast: bool,
    capacity: int | None = None,
    initial_bikes: int | None = None,
    daily_budget: int | None = None,
) -> BikeEnv:
    return BikeEnv(
        station_ids=study.stations,
        dist_km=study.dist_km,
        forecast_dep=study.forecast_dep,
        forecast_arr=study.forecast_arr,
        capacity=cfg.capacity if capacity is None else int(capacity),
        initial_bikes=cfg.initial_bikes if initial_bikes is None else int(initial_bikes),
        daily_budget=cfg.daily_budget if daily_budget is None else int(daily_budget),
        move_batch=cfg.move_batch,
        move_penalty=cfg.move_penalty,
        include_forecast=include_forecast,
    )


def run_episode(env: BikeEnv, day, policy) -> dict:
    obs, mask = env.reset(day)
    done = False
    info: dict = {}
    while not done:
        action = int(policy.act(obs, mask))
        obs, _reward, done, info, mask = env.step(action)
    if "summary" not in info:
        raise RuntimeError("Episode ended without a summary.")
    return info["summary"]


def decision_budgets(env: BikeEnv, day, policy) -> np.ndarray:
    """Moves still available at each decision, before that decision's transfer."""
    obs, mask = env.reset(day)
    remaining = np.empty(env.n_steps, dtype=np.int64)
    step = 0
    done = False
    while not done:
        remaining[step] = int(env.budget)
        action = int(policy.act(obs, mask))
        obs, _reward, done, _info, mask = env.step(action)
        step += 1
    if step != env.n_steps:
        raise RuntimeError("Budget trace did not cover every decision.")
    return remaining


def mean_daily_cost(rows: list[dict]) -> float:
    if not rows:
        raise ValueError("No episodes to score.")
    return float(np.mean([row["cost"] for row in rows]))

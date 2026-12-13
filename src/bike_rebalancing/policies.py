"""Baselines that see the observation and the legal-action mask only."""

from __future__ import annotations

import numpy as np

from bike_rebalancing.features import (
    budget_from_obs,
    build_actions,
    inventory_from_obs,
    move_quantity,
    slot_pair,
    step_from_obs,
    weekday_from_obs,
)


class NoRebalance:
    name = "norebalance"

    def act(self, obs: np.ndarray, mask: np.ndarray) -> int:
        del obs, mask
        return 0


class InventoryGreedy:
    """Move only when the post-move deviation from half-full strictly falls.

    Equal scores keep the smallest action index, so a tie with holding stays put.
    """

    name = "inventory_greedy"

    def __init__(self, n_stations: int, capacity: int, daily_budget: int, move_batch: int) -> None:
        self.n = n_stations
        self.capacity = capacity
        self.daily_budget = daily_budget
        self.move_batch = move_batch
        self.actions = build_actions(n_stations)
        self.target = capacity / 2.0

    def act(self, obs: np.ndarray, mask: np.ndarray) -> int:
        inventory = inventory_from_obs(obs, self.n, self.capacity)
        budget = budget_from_obs(obs, self.n, self.daily_budget)
        best = 0
        best_score = self._score(inventory)
        for index, (origin, dest) in enumerate(self.actions):
            if index == 0 or not mask[index]:
                continue
            quantity = move_quantity(
                int(inventory[origin]),
                int(self.capacity - inventory[dest]),
                budget,
                self.move_batch,
            )
            trial = inventory.copy()
            trial[origin] -= quantity
            trial[dest] += quantity
            score = self._score(trial)
            if score < best_score - 1e-12:
                best = index
                best_score = score
        return best

    def _score(self, inventory: np.ndarray) -> float:
        return float(np.abs(inventory - self.target).sum())


class ForecastGreedy:
    """Minimize predicted one-hour dock violations plus the move penalty.

    The one-hour forecast is the sum of the next two half-hour training means.
    The second bin is zero at the 21:30 decision. A move is taken only when its
    score is strictly better than holding. Ties keep the smaller action index.
    """

    name = "forecast_greedy"

    def __init__(
        self,
        n_stations: int,
        capacity: int,
        daily_budget: int,
        move_batch: int,
        move_penalty: float,
        forecast_dep: np.ndarray,
        forecast_arr: np.ndarray,
        n_steps: int,
    ) -> None:
        self.n = n_stations
        self.capacity = capacity
        self.daily_budget = daily_budget
        self.move_batch = move_batch
        self.move_penalty = move_penalty
        self.forecast_dep = forecast_dep
        self.forecast_arr = forecast_arr
        self.n_steps = n_steps
        self.actions = build_actions(n_stations)

    def act(self, obs: np.ndarray, mask: np.ndarray) -> int:
        inventory = inventory_from_obs(obs, self.n, self.capacity)
        budget = budget_from_obs(obs, self.n, self.daily_budget)
        step = step_from_obs(obs, self.n_steps)
        is_weekday = weekday_from_obs(obs)
        dep1, arr1, dep2, arr2 = slot_pair(
            self.forecast_dep, self.forecast_arr, is_weekday, step, self.n_steps
        )
        expected_dep = dep1 + dep2
        expected_arr = arr1 + arr2
        best = 0
        best_score = self._score(inventory, expected_dep, expected_arr, 0)
        for index, (origin, dest) in enumerate(self.actions):
            if index == 0 or not mask[index]:
                continue
            quantity = move_quantity(
                int(inventory[origin]),
                int(self.capacity - inventory[dest]),
                budget,
                self.move_batch,
            )
            trial = inventory.copy()
            trial[origin] -= quantity
            trial[dest] += quantity
            score = self._score(trial, expected_dep, expected_arr, quantity)
            if score < best_score - 1e-12:
                best = index
                best_score = score
        return best

    def _score(self, inventory: np.ndarray, expected_dep: np.ndarray, expected_arr: np.ndarray, moved: int) -> float:
        predicted = inventory.astype(np.float64) + expected_arr - expected_dep
        shortage = np.maximum(0.0, -predicted).sum()
        overflow = np.maximum(0.0, predicted - self.capacity).sum()
        return float(shortage + overflow + self.move_penalty * moved)

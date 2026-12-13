"""Finite-horizon Jersey City rebalancing environment."""

from __future__ import annotations

import heapq
from typing import Any

import numpy as np

from bike_rebalancing.constants import (
    AM_PEAK,
    CLOSE_NS,
    N_STEPS,
    OPEN_NS,
    PM_PEAK,
    STEP_NS,
)
from bike_rebalancing.episodes import DayEvents
from bike_rebalancing.features import (
    budget_index,
    build_actions,
    inv_slice,
    move_quantity,
    obs_dim,
    pack_forecast,
    transit_index,
)


class BikeEnv:
    def __init__(
        self,
        station_ids: list[str],
        dist_km: np.ndarray,
        forecast_dep: np.ndarray,
        forecast_arr: np.ndarray,
        capacity: int,
        initial_bikes: int,
        daily_budget: int,
        move_batch: int = 2,
        move_penalty: float = 0.1,
        include_forecast: bool = False,
    ) -> None:
        self.station_ids = list(station_ids)
        self.n = len(station_ids)
        self.dist_km = np.asarray(dist_km, dtype=np.float64)
        self.forecast_dep = np.asarray(forecast_dep, dtype=np.float64)
        self.forecast_arr = np.asarray(forecast_arr, dtype=np.float64)
        self.capacity = int(capacity)
        self.initial = int(initial_bikes)
        self.budget_max = int(daily_budget)
        self.move_batch = int(move_batch)
        self.move_penalty = float(move_penalty)
        self.include_forecast = bool(include_forecast)
        self.n_steps = N_STEPS
        self.actions = build_actions(self.n)
        self.n_actions = len(self.actions)
        self.obs_dim = obs_dim(self.n, self.include_forecast)
        self.total_bikes = self.n * self.initial
        self.nearest = self._nearest_order()
        if self.initial > self.capacity:
            raise ValueError("Initial inventory exceeds capacity.")
        if self.total_bikes > self.n * self.capacity:
            raise ValueError("Fleet does not fit in the docks.")
        self.day: DayEvents | None = None

    def _nearest_order(self) -> list[np.ndarray]:
        order = []
        for origin in range(self.n):
            others = [dest for dest in range(self.n) if dest != origin]
            others.sort(key=lambda dest: (float(self.dist_km[origin, dest]), dest))
            order.append(np.asarray(others, dtype=np.int64))
        return order

    def _decision_ns(self, step: int) -> int:
        return OPEN_NS + step * STEP_NS

    def _check(self) -> None:
        if np.any(self.inv < 0) or np.any(self.inv > self.capacity):
            raise AssertionError(f"Inventory left the dock bounds: {self.inv.tolist()}")
        if self.budget < 0:
            raise AssertionError("Budget became negative.")
        if int(self.inv.sum()) + int(self.in_transit) != self.total_bikes:
            raise AssertionError(
                f"Fleet not conserved: docked {int(self.inv.sum())} + in transit {self.in_transit} != {self.total_bikes}"
            )

    def legal_mask(self) -> np.ndarray:
        mask = np.zeros(self.n_actions, dtype=bool)
        mask[0] = True
        for index, (origin, dest) in enumerate(self.actions):
            if index == 0:
                continue
            if move_quantity(int(self.inv[origin]), int(self.capacity - self.inv[dest]), int(self.budget), self.move_batch) > 0:
                mask[index] = True
        return mask

    def observe(self) -> np.ndarray:
        if self.day is None:
            raise RuntimeError("Call reset before observe.")
        if not 0 <= self.k < self.n_steps:
            raise RuntimeError("Observation is only defined at a decision step.")
        minute = 6 * 60 + self.k * 30
        angle = 2.0 * np.pi * minute / 1440.0
        obs = np.empty(self.obs_dim, dtype=np.float32)
        obs[0] = np.float32(np.sin(angle))
        obs[1] = np.float32(np.cos(angle))
        obs[2] = np.float32((self.n_steps - self.k) / self.n_steps)
        obs[3] = np.float32(1.0 if self.day.is_weekday else 0.0)
        obs[inv_slice(self.n)] = (self.inv / self.capacity).astype(np.float32)
        obs[transit_index(self.n)] = np.float32(self.in_transit / (self.n * self.capacity))
        obs[budget_index(self.n)] = np.float32(self.budget / self.budget_max)
        if self.include_forecast:
            packed = pack_forecast(self.forecast_dep, self.forecast_arr, self.day.is_weekday, self.k, self.n_steps)
            obs[budget_index(self.n) + 1 :] = packed.astype(np.float32)
        return obs

    def reset(self, day: DayEvents, initial: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
        self._check_day(day)
        self.day = day
        if initial is None:
            self.inv = np.full(self.n, self.initial, dtype=np.int64)
        else:
            self.inv = np.asarray(initial, dtype=np.int64).copy()
            if self.inv.shape != (self.n,) or np.any(self.inv < 0) or np.any(self.inv > self.capacity):
                raise ValueError("Initial inventory is outside the docks.")
        self.total_bikes = int(self.inv.sum())
        self.budget = self.budget_max
        self.in_transit = 0
        self.pending: list[tuple[int, str, int, int]] = []
        self.di = 0
        self.k = 0
        self.n_success = 0
        self.n_delivered = 0
        self.total_moves = 0
        self.total_bike_km = 0.0
        self.step_rewards: list[float] = []
        self.step_costs: list[float] = []
        n_req = day.n_requests
        self.req_unmet = np.zeros(n_req, dtype=np.int8)
        self.req_diverted = np.zeros(n_req, dtype=np.int8)
        self._boundary_f = self._deliver_at(self._decision_ns(0))
        self._check()
        return self.observe(), self.legal_mask()

    def step(self, action: int) -> tuple[np.ndarray, float, bool, dict[str, Any], np.ndarray]:
        if self.day is None or self.k >= self.n_steps:
            raise RuntimeError("Episode is not waiting for an action.")
        action = int(action)
        mask = self.legal_mask()
        if action < 0 or action >= self.n_actions or not mask[action]:
            raise RuntimeError(f"Illegal action {action}.")
        diversions = self._boundary_f
        self._boundary_f = 0
        moved, bike_km = self._execute(action)
        t0 = self._decision_ns(self.k)
        unmet, interval_diversions = self._process_interval(t0, t0 + STEP_NS)
        diversions += interval_diversions
        if self.k == self.n_steps - 1:
            if self.di != self.day.n_requests:
                raise AssertionError("A departure was left unprocessed at 22:00.")
            diversions += self._flush()
        reward = -(unmet + diversions + self.move_penalty * moved)
        cost = unmet + diversions + self.move_penalty * moved
        self.step_rewards.append(float(reward))
        self.step_costs.append(float(cost))
        self.total_moves += moved
        info: dict[str, Any] = {
            "unmet": int(unmet),
            "diversions": int(diversions),
            "moves": int(moved),
            "reward": float(reward),
            "bike_km": float(bike_km),
            "cost": float(cost),
        }
        self.k += 1
        done = self.k == self.n_steps
        if done:
            self._finalize(info)
            next_obs = np.zeros(self.obs_dim, dtype=np.float32)
            next_mask = np.zeros(self.n_actions, dtype=bool)
            next_mask[0] = True
        else:
            self._boundary_f = self._deliver_at(self._decision_ns(self.k))
            self._check()
            next_obs = self.observe()
            next_mask = self.legal_mask()
        return next_obs, float(reward), done, info, next_mask

    def _execute(self, action: int) -> tuple[int, float]:
        if action == 0:
            return 0, 0.0
        origin, dest = self.actions[action]
        quantity = move_quantity(
            int(self.inv[origin]),
            int(self.capacity - self.inv[dest]),
            int(self.budget),
            self.move_batch,
        )
        if quantity <= 0:
            raise RuntimeError("Masked action produced a zero move.")
        self.inv[origin] -= quantity
        self.inv[dest] += quantity
        self.budget -= quantity
        bike_km = float(quantity * self.dist_km[origin, dest])
        self.total_bike_km += bike_km
        self._check()
        return quantity, bike_km

    def _process_interval(self, t0: int, t1: int) -> tuple[int, int]:
        if self.pending and self.pending[0][0] <= t0:
            raise AssertionError("A return at or before the decision time was not consumed.")
        unmet = 0
        diversions = 0
        assert self.day is not None
        while True:
            next_return = None
            if self.pending and self.pending[0][0] < t1:
                next_return = self.pending[0][0]
            next_depart = None
            if self.di < self.day.n_requests and int(self.day.start_ns[self.di]) < t1:
                next_depart = int(self.day.start_ns[self.di])
                if next_depart < t0:
                    raise AssertionError("A departure before the decision time was not consumed.")
            if next_return is None and next_depart is None:
                break
            if next_return is not None and (next_depart is None or next_return <= next_depart):
                diversions += self._deliver_at(next_return)
            else:
                unmet += self._depart_at(int(next_depart))
        return unmet, diversions

    def _depart_at(self, timestamp: int) -> int:
        assert self.day is not None
        unmet = 0
        while self.di < self.day.n_requests and int(self.day.start_ns[self.di]) == timestamp:
            origin = int(self.day.origin[self.di])
            dest = int(self.day.dest[self.di])
            if self.inv[origin] <= 0:
                self.req_unmet[self.di] = 1
                unmet += 1
            else:
                self.inv[origin] -= 1
                self.in_transit += 1
                self.n_success += 1
                return_ns = int(self.day.return_ns[self.di])
                if return_ns <= timestamp:
                    raise AssertionError("Return time is not after the rental.")
                heapq.heappush(
                    self.pending,
                    (return_ns, str(self.day.ride_id[self.di]), dest, int(self.di)),
                )
            self.di += 1
            self._check()
        return unmet

    def _deliver_at(self, timestamp: int) -> int:
        diversions = 0
        while self.pending and self.pending[0][0] == timestamp:
            _when, _ride, dest, request_index = heapq.heappop(self.pending)
            self.in_transit -= 1
            self.n_delivered += 1
            if self.inv[dest] < self.capacity:
                self.inv[dest] += 1
            else:
                alternate = self._nearest_free(dest)
                self.inv[alternate] += 1
                self.req_diverted[request_index] = 1
                diversions += 1
            self._check()
        return diversions

    def _nearest_free(self, dest: int) -> int:
        for candidate in self.nearest[dest]:
            if self.inv[candidate] < self.capacity:
                return int(candidate)
        raise AssertionError("A returning bike found every selected dock full.")

    def _flush(self) -> int:
        diversions = 0
        while self.pending:
            diversions += self._deliver_at(self.pending[0][0])
        return diversions

    def _finalize(self, info: dict[str, Any]) -> None:
        assert self.day is not None
        if self.in_transit != 0 or self.pending:
            raise AssertionError("In-transit bikes remained after the end-of-day flush.")
        if self.n_success + int(self.req_unmet.sum()) != self.day.n_requests:
            raise AssertionError("Requests do not equal successes plus unmet rentals.")
        if self.n_delivered != self.n_success:
            raise AssertionError("Successful rentals and returns diverged.")
        if int(self.req_diverted.sum()) > self.n_success:
            raise AssertionError("Diversions exceed successful rentals.")
        self._check()
        component_cost = float(self.req_unmet.sum() + self.req_diverted.sum() + self.move_penalty * self.total_moves)
        reward_sum = float(sum(self.step_rewards))
        if abs(reward_sum + component_cost) > 1e-9:
            raise AssertionError(f"Reward sum {-reward_sum} does not match daily cost {component_cost}.")
        if abs(sum(self.step_costs) - component_cost) > 1e-9:
            raise AssertionError("Step costs do not add up to the daily total.")
        summary = self.summary()
        summary["return"] = reward_sum
        info["summary"] = summary

    def summary(self) -> dict[str, Any]:
        assert self.day is not None
        unmet = int(self.req_unmet.sum())
        diversions = int(self.req_diverted.sum())
        successes = int(self.n_success)
        cost = float(unmet + diversions + self.move_penalty * self.total_moves)
        am = self._peak(*AM_PEAK)
        pm = self._peak(*PM_PEAK)
        return {
            "date": self.day.date.isoformat(),
            "is_weekday": bool(self.day.is_weekday),
            "requests": int(self.day.n_requests),
            "unmet": unmet,
            "diversions": diversions,
            "successes": successes,
            "moves": int(self.total_moves),
            "bike_km": float(self.total_bike_km),
            "cost": cost,
            "budget_used": int(self.budget_max - self.budget),
            "am_requests": am[0],
            "am_unmet": am[1],
            "am_diversions": am[2],
            "am_successes": am[3],
            "pm_requests": pm[0],
            "pm_unmet": pm[1],
            "pm_diversions": pm[2],
            "pm_successes": pm[3],
        }

    def _peak(self, start: int, end: int) -> tuple[int, int, int, int]:
        assert self.day is not None
        if not self.day.is_weekday or self.day.n_requests == 0:
            return 0, 0, 0, 0
        clock = self.day.start_ns
        mask = (clock >= start) & (clock < end)
        requests = int(mask.sum())
        unmet = int(self.req_unmet[mask].sum())
        diversions = int(self.req_diverted[mask].sum())
        successes = requests - unmet
        return requests, unmet, diversions, successes

    @staticmethod
    def _check_day(day: DayEvents) -> None:
        if len(day.start_ns) and (np.any(day.start_ns < OPEN_NS) or np.any(day.start_ns >= CLOSE_NS)):
            raise AssertionError("Day events include a rental outside 06:00-22:00.")
        if len(day.start_ns) > 1:
            order = [(int(day.start_ns[i]), str(day.ride_id[i])) for i in range(len(day.start_ns))]
            if order != sorted(order):
                raise AssertionError("Day events are not sorted by time and ride_id.")

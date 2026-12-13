"""Simulator invariants and a hand-checked reward example."""

from datetime import date

import numpy as np
import pytest

from bike_rebalancing.constants import N_STEPS
from bike_rebalancing.features import (
    budget_from_obs,
    build_actions,
    inventory_from_obs,
    pack_forecast,
    step_from_obs,
    weekday_from_obs,
)
from bike_rebalancing.policies import ForecastGreedy, InventoryGreedy, NoRebalance
from tests.toy import Scripted, clock, make_day, make_env, rollout, zeros_forecast


def test_action_count_and_forecast_truncation():
    assert len(build_actions(8)) == 57
    assert len(build_actions(2)) == 3
    dep = np.zeros((2, 2, 32))
    arr = np.zeros((2, 2, 32))
    dep[0, :, :] = 1
    arr[0, :, :] = 2
    packed = pack_forecast(dep, arr, True, 31, 32)
    assert packed[0] == 1 and packed[1] == 2
    assert packed[2] == 0 and packed[3] == 0
    packed = pack_forecast(dep, arr, True, 0, 32)
    assert packed[2] == 1 and packed[3] == 2


def test_observation_roundtrip():
    env = make_env(capacity=30, initial=15, budget=20)
    day = make_day([])
    obs, mask = env.reset(day)
    assert mask[0] and mask.sum() >= 1
    for step in range(N_STEPS):
        assert step_from_obs(obs, N_STEPS) == step
        assert weekday_from_obs(obs) is True
        assert np.array_equal(inventory_from_obs(obs, 2, 30), env.inv)
        assert budget_from_obs(obs, 2, 20) == env.budget
        if step == N_STEPS - 1:
            break
        obs, _, done, _, _ = env.step(0)
        assert not done or step == N_STEPS - 2


def test_empty_day_is_free():
    env = make_env()
    infos = rollout(env, make_day([]), NoRebalance())
    assert len(infos) == 32
    summary = infos[-1]["summary"]
    assert summary["requests"] == 0
    assert summary["cost"] == 0
    assert summary["moves"] == 0
    assert env.in_transit == 0


def test_unmet_rental_creates_no_return():
    env = make_env(capacity=1, initial=0, budget=2)
    day = make_day([("a", 6, 0, 0, 1, 30 * 60)])
    infos = rollout(env, day, NoRebalance(), initial=np.array([0, 0]))
    summary = infos[-1]["summary"]
    assert summary["unmet"] == 1
    assert summary["successes"] == 0
    assert summary["diversions"] == 0
    assert env.n_delivered == 0
    assert summary["cost"] == 1


def test_same_timestamp_return_before_rental():
    env = make_env(capacity=1, initial=0, budget=2)
    day = make_day(
        [
            ("r", 6, 0, 1, 0, 30 * 60),
            ("s", 6, 30, 0, 1, 30 * 60),
        ]
    )
    infos = rollout(env, day, NoRebalance(), initial=np.array([0, 1]))
    summary = infos[-1]["summary"]
    assert summary["unmet"] == 0
    assert summary["successes"] == 2
    assert env.n_delivered == 2


def test_full_dock_diversion_and_cross_slot_return():
    env = make_env(capacity=1, initial=1, budget=2)
    day = make_day([("c", 6, 0, 0, 1, 30 * 60)])
    infos = rollout(env, day, NoRebalance())
    assert infos[0]["diversions"] == 0
    assert infos[0]["unmet"] == 0
    assert infos[1]["diversions"] == 1
    summary = infos[-1]["summary"]
    assert summary["diversions"] == 1
    assert summary["unmet"] == 0
    assert summary["cost"] == 1
    assert list(env.inv) == [1, 1]

    env = make_env(capacity=2, initial=1, budget=2)
    day = make_day([("late", 6, 10, 0, 1, 40 * 60)])
    obs, mask = env.reset(day, initial=np.array([1, 0]))
    obs, _, done, info, mask = env.step(0)
    assert info["unmet"] == 0
    assert env.in_transit == 1
    assert not done
    env.step(0)
    assert env.in_transit == 0
    assert env.n_delivered == 1


def test_end_of_day_flush_counts_on_the_last_step():
    env = make_env(capacity=1, initial=1, budget=2)
    day = make_day([("night", 21, 40, 0, 1, 30 * 60)])
    infos = rollout(env, day, NoRebalance())
    assert all(info["diversions"] == 0 for info in infos[:-1])
    assert infos[-1]["diversions"] == 1
    assert infos[-1]["summary"]["successes"] == 1
    assert env.in_transit == 0
    assert int(env.inv.sum()) == 2


def test_budget_exhaustion_masks_moves():
    env = make_env(capacity=5, initial=0, budget=1, move_batch=2)
    day = make_day([])
    obs, mask = env.reset(day, initial=np.array([5, 0]))
    assert mask[1] and not mask[2]
    obs, reward, _, info, mask = env.step(1)
    assert info["moves"] == 1
    assert reward == pytest.approx(-0.1)
    assert env.budget == 0
    assert list(env.inv) == [4, 1]
    assert mask.tolist() == [True, False, False]


def test_hand_checked_daily_cost():
    """Two rentals at 06:10 after a two-bike move.

    Stations start at [2, 0], capacity 2, budget 2. Action 1 moves both bikes
    from station 0 to station 1. Ride 'a' then finds station 0 empty. Ride 'b'
    leaves station 1 and returns at 06:30. Daily cost is 1 + 0.1 * 2 = 1.2.
    """
    env = make_env(capacity=2, initial=0, budget=2, move_penalty=0.1)
    env.dist_km[:] = np.array([[0.0, 1.5], [1.5, 0.0]])
    day = make_day(
        [
            ("a", 6, 10, 0, 1, 40 * 60),
            ("b", 6, 10, 1, 0, 20 * 60),
        ]
    )
    actions = [1] + [0] * 31
    infos = rollout(env, day, Scripted(actions), initial=np.array([2, 0]))
    assert infos[0]["unmet"] == 1
    assert infos[0]["moves"] == 2
    assert infos[0]["diversions"] == 0
    assert infos[0]["reward"] == pytest.approx(-1.2)
    assert infos[0]["bike_km"] == pytest.approx(3.0)
    summary = infos[-1]["summary"]
    assert summary["requests"] == 2
    assert summary["successes"] == 1
    assert summary["unmet"] == 1
    assert summary["diversions"] == 0
    assert summary["moves"] == 2
    assert summary["cost"] == pytest.approx(1.2)
    assert summary["return"] == pytest.approx(-1.2)
    assert list(env.inv) == [1, 1]
    assert env.in_transit == 0


def test_greedy_policies_use_only_the_observation():
    env = make_env(capacity=4, initial=0, budget=2)
    day = make_day([])
    obs, mask = env.reset(day, initial=np.array([4, 0]))
    inventory = InventoryGreedy(2, 4, 2, 2)
    assert inventory.act(obs, mask) == 1
    obs, mask = env.reset(day, initial=np.array([3, 1]))
    assert inventory.act(obs, mask) == 0

    dep, arr = zeros_forecast(2)
    dep[0, 0, 0] = 2
    arr[0, 1, 0] = 2
    env.forecast_dep = dep
    env.forecast_arr = arr
    forecast = ForecastGreedy(2, 2, 2, 2, 0.1, dep, arr, 32)
    obs, mask = env.reset(day, initial=np.array([0, 2]))
    assert forecast.act(obs, mask) == 2
    assert weekday_from_obs(obs)
    assert step_from_obs(obs, 32) == 0
    assert clock(6, 0) < clock(6, 30)

"""DQN targets, leakage, and same-seed reproduction on a toy study."""

from dataclasses import replace
from datetime import date, datetime

import numpy as np
import pandas as pd
import pytest
import torch

from bike_rebalancing.config import load_config
from bike_rebalancing.dqn import epsilon_at, masked_max, td_targets
from bike_rebalancing.policies import InventoryGreedy
from bike_rebalancing.study import Study, build_study, choose_stations
from bike_rebalancing.train import train_dqn
from tests.toy import make_day, make_env, zeros_forecast

ROOT = pytest.importorskip("pathlib").Path(__file__).resolve().parents[1]


def test_terminal_target_ignores_future_value_and_illegal_actions():
    rewards = torch.tensor([1.0, -2.0])
    dones = torch.tensor([1.0, 0.0])
    next_q = torch.tensor([[100.0, 5.0], [3.0, 50.0]])
    mask = torch.tensor([[True, False], [False, True]])
    target = td_targets(rewards, dones, next_q, mask, gamma=1.0)
    assert target[0].item() == pytest.approx(1.0)
    assert target[1].item() == pytest.approx(48.0)
    assert masked_max(next_q, mask)[1].item() == pytest.approx(50.0)


def test_epsilon_schedule():
    total = 1500 * 32
    assert epsilon_at(0, total, 0.6, 1.0, 0.05) == pytest.approx(1.0)
    assert epsilon_at(int(round(0.6 * total)), total, 0.6, 1.0, 0.05) == pytest.approx(0.05)
    assert epsilon_at(total, total, 0.6, 1.0, 0.05) == pytest.approx(0.05)
    assert epsilon_at(int(round(0.3 * total)), total, 0.6, 1.0, 0.05) == pytest.approx(0.525)


def test_future_event_does_not_change_earlier_decisions():
    early = [("m", 6, 10, 0, 1, 20 * 60), ("a", 12, 0, 0, 1, 15 * 60)]
    changed = [("m", 6, 10, 0, 1, 20 * 60), ("a", 12, 0, 1, 0, 15 * 60)]
    env = make_env(capacity=4, initial=2, budget=4)
    policy = InventoryGreedy(2, 4, 4, 2)

    def trace(trips):
        day = make_day(trips)
        obs, mask = env.reset(day)
        saved = []
        for _ in range(13):
            action = policy.act(obs, mask)
            saved.append((obs.copy(), action, mask.copy()))
            obs, _, done, _, mask = env.step(action)
            assert not done
        return saved

    left = trace(early)
    right = trace(changed)
    for (obs_a, action_a, mask_a), (obs_b, action_b, mask_b) in zip(left, right):
        assert action_a == action_b
        assert np.array_equal(mask_a, mask_b)
        assert np.allclose(obs_a, obs_b)


def test_validation_trips_do_not_change_training_stations_or_forecast():
    cfg = replace(load_config(ROOT / "configs" / "default.yaml"), n_stations=2)

    def frame(include_extra: bool) -> pd.DataFrame:
        rows = []
        for index in range(6):
            start = datetime(2025, 5, 6, 8, index, 0)
            end = datetime(2025, 5, 6, 8, index + 10, 0)
            rows.append(("A", "B", start, end, f"tr{index}"))
        if include_extra:
            start = datetime(2025, 9, 3, 9, 0, 0)
            end = datetime(2025, 9, 3, 9, 20, 0)
            for index in range(4):
                rows.append(("Z", "Y", start, end, f"va{index}"))
        records = []
        for origin, dest, start, end, ride_id in rows:
            records.append(
                {
                    "eligible": True,
                    "start_date": start.date(),
                    "start_station_id": origin,
                    "end_station_id": dest,
                    "start_station_name": origin,
                    "end_station_name": dest,
                    "start_lat": 40.7 if origin == "A" else 40.8,
                    "start_lng": -74.0,
                    "end_lat": 40.71 if dest == "B" else 40.81,
                    "end_lng": -74.05,
                    "start_ns": (start.hour * 3600 + start.minute * 60) * 1_000_000_000,
                    "return_ns": (end.hour * 3600 + end.minute * 60) * 1_000_000_000,
                    "ride_id": ride_id,
                    "started_at": start,
                    "ended_at": end,
                    "rideable_type": "classic_bike",
                }
            )
        return pd.DataFrame(records)

    first = build_study(frame(False), cfg)
    second = build_study(frame(True), cfg)
    assert first.stations == second.stations == ["A", "B"]
    assert np.allclose(first.forecast_dep, second.forecast_dep)
    assert np.allclose(first.forecast_arr, second.forecast_arr)
    assert first.meta["retention"]["val"]["internal"] == 0
    assert second.meta["retention"]["val"]["internal"] == 0


def test_isolated_station_is_replaced_from_the_rank_list():
    ranked = ["C", "A", "B", "D"]
    edges = {("A", "B"), ("A", "D"), ("B", "D")}
    selected, notes = choose_stations(ranked, edges, 3)
    assert set(selected) == {"A", "B", "D"}
    assert notes[0]["removed"] == "C"
    assert notes[0]["inserted"] == "D"


def _tiny_study() -> Study:
    dep, arr = zeros_forecast(2)
    day = make_day([("a", 8, 0, 0, 1, 20 * 60), ("b", 9, 0, 1, 0, 20 * 60)])
    val = make_day([("v", 8, 15, 0, 1, 15 * 60)], day=date(2025, 9, 2))
    return Study(
        stations=["A", "B"],
        station_names={"A": "A", "B": "B"},
        rank_table=pd.DataFrame(),
        coords=np.zeros((2, 2)),
        coord_source={},
        dist_km=np.array([[0.0, 1.0], [1.0, 0.0]]),
        forecast_dep=dep,
        forecast_arr=arr,
        n_weekday=1,
        n_weekend=1,
        days={"train": [day, day], "val": [val], "test": [val]},
        flow_matrix=np.zeros((2, 2), dtype=np.int64),
        hourly=pd.DataFrame(),
        commute=pd.DataFrame(),
        replacement_notes=[],
    )


def _tiny_config():
    cfg = load_config(ROOT / "configs" / "default.yaml")
    return replace(
        cfg,
        warmup_steps=0,
        batch_size=8,
        update_every=1,
        target_every=1000,
        replay_capacity=1000,
        val_every=2,
        episodes=4,
        capacity=4,
        initial_bikes=2,
        daily_budget=4,
    )


def _weights(path):
    blob = torch.load(path, map_location="cpu", weights_only=False)
    return blob["state_dict"]


def test_same_seed_and_resume_match(tmp_path):
    study = _tiny_study()
    cfg = _tiny_config()
    fresh = tmp_path / "fresh"
    halted = tmp_path / "halted"
    first = train_dqn(study, cfg, "vanilla_dqn", 0, fresh, episodes=4, val_every=2, resume=False)
    assert first["optimizer_steps"] == 4 * 32 - 8 + 1
    train_dqn(study, cfg, "vanilla_dqn", 0, halted, episodes=4, val_every=2, resume=False, halt_after=2)
    second = train_dqn(study, cfg, "vanilla_dqn", 0, halted, episodes=4, val_every=2, resume=True)
    left = pd.read_csv(fresh / "logs" / "vanilla_dqn_seed0.csv")
    right = pd.read_csv(halted / "logs" / "vanilla_dqn_seed0.csv")
    assert np.allclose(left["train_cost"], right["train_cost"])
    for key, value in _weights(fresh / "models" / "vanilla_dqn_seed0.pt").items():
        assert torch.equal(value, _weights(halted / "models" / "vanilla_dqn_seed0.pt")[key])
    again = train_dqn(study, cfg, "vanilla_dqn", 0, tmp_path / "again", episodes=4, val_every=2, resume=False)
    assert again["best_val_mean_daily_cost"] == pytest.approx(first["best_val_mean_daily_cost"])
    assert second["optimizer_steps"] == first["optimizer_steps"]

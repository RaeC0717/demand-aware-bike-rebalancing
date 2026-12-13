"""Load the experiment YAML into a typed configuration."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from pathlib import Path

import yaml

from bike_rebalancing.constants import CLOSE_MINUTE, OPEN_MINUTE, STEP_MINUTES


def _as_date(value: str) -> date:
    year, month, day = (int(part) for part in str(value).split("-"))
    return date(year, month, day)


@dataclass
class Config:
    raw_dir: Path
    processed_dir: Path
    results_dir: Path
    train_start: date
    train_end: date
    val_start: date
    val_end: date
    test_start: date
    test_end: date
    service_open: str
    service_close: str
    step_minutes: int
    min_duration_sec: int
    max_duration_sec: int
    n_stations: int
    capacity: int
    initial_bikes: int
    daily_budget: int
    move_batch: int
    move_penalty: float
    gamma: float
    earth_radius_km: float
    hidden: int
    lr: float
    replay_capacity: int
    batch_size: int
    warmup_steps: int
    update_every: int
    target_every: int
    grad_clip: float
    eps_start: float
    eps_end: float
    eps_decay_frac: float
    episodes: int
    val_every: int
    seeds: list[int]
    bootstrap_samples: int
    bootstrap_seed: int
    capacities: list[int]
    smoke_episodes: int
    smoke_seed: int
    preprocess_version: str

    def validate(self) -> None:
        if self.service_open != "06:00" or self.service_close != "22:00":
            raise ValueError("This build implements the 06:00-22:00 service window.")
        if self.step_minutes != STEP_MINUTES:
            raise ValueError(f"step_minutes must be {STEP_MINUTES}.")
        if OPEN_MINUTE != 6 * 60 or CLOSE_MINUTE != 22 * 60:
            raise ValueError("Service constants drifted from 06:00-22:00.")
        if self.min_duration_sec <= 0 or self.max_duration_sec < self.min_duration_sec:
            raise ValueError("Duration bounds are inconsistent.")
        if self.n_stations < 2:
            raise ValueError("n_stations must be at least 2.")
        if not (0 <= self.initial_bikes <= self.capacity):
            raise ValueError("initial_bikes must lie inside capacity.")
        if self.daily_budget < 0 or self.move_batch < 1:
            raise ValueError("Budget and move batch must be non-negative / positive.")
        if not (0.0 < self.eps_decay_frac <= 1.0):
            raise ValueError("eps_decay_frac must lie in (0, 1].")
        if self.gamma < 0.0 or self.gamma > 1.0:
            raise ValueError("gamma must lie in [0, 1].")


def load_config(path: str | Path) -> Config:
    with open(path, "r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle)
    cfg = Config(
        raw_dir=Path(raw["raw_dir"]),
        processed_dir=Path(raw["processed_dir"]),
        results_dir=Path(raw["results_dir"]),
        train_start=_as_date(raw["train_start"]),
        train_end=_as_date(raw["train_end"]),
        val_start=_as_date(raw["val_start"]),
        val_end=_as_date(raw["val_end"]),
        test_start=_as_date(raw["test_start"]),
        test_end=_as_date(raw["test_end"]),
        service_open=str(raw["service_open"]),
        service_close=str(raw["service_close"]),
        step_minutes=int(raw["step_minutes"]),
        min_duration_sec=int(raw["min_duration_sec"]),
        max_duration_sec=int(raw["max_duration_sec"]),
        n_stations=int(raw["n_stations"]),
        capacity=int(raw["capacity"]),
        initial_bikes=int(raw["initial_bikes"]),
        daily_budget=int(raw["daily_budget"]),
        move_batch=int(raw["move_batch"]),
        move_penalty=float(raw["move_penalty"]),
        gamma=float(raw["gamma"]),
        earth_radius_km=float(raw["earth_radius_km"]),
        hidden=int(raw["hidden"]),
        lr=float(raw["lr"]),
        replay_capacity=int(raw["replay_capacity"]),
        batch_size=int(raw["batch_size"]),
        warmup_steps=int(raw["warmup_steps"]),
        update_every=int(raw["update_every"]),
        target_every=int(raw["target_every"]),
        grad_clip=float(raw["grad_clip"]),
        eps_start=float(raw["eps_start"]),
        eps_end=float(raw["eps_end"]),
        eps_decay_frac=float(raw["eps_decay_frac"]),
        episodes=int(raw["episodes"]),
        val_every=int(raw["val_every"]),
        seeds=[int(seed) for seed in raw["seeds"]],
        bootstrap_samples=int(raw["bootstrap_samples"]),
        bootstrap_seed=int(raw["bootstrap_seed"]),
        capacities=[int(value) for value in raw["capacities"]],
        smoke_episodes=int(raw["smoke_episodes"]),
        smoke_seed=int(raw["smoke_seed"]),
        preprocess_version=str(raw["preprocess_version"]),
    )
    cfg.validate()
    return cfg

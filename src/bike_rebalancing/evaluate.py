"""Evaluate baselines and locked DQN checkpoints."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from bike_rebalancing.config import Config
from bike_rebalancing.constants import N_STEPS
from bike_rebalancing.dqn import DQNAgent
from bike_rebalancing.policies import ForecastGreedy, InventoryGreedy, NoRebalance
from bike_rebalancing.rollout import decision_budgets, make_env, run_episode
from bike_rebalancing.study import Study
from bike_rebalancing.train import GreedyPolicy

METHODS = (
    "norebalance",
    "inventory_greedy",
    "forecast_greedy",
    "vanilla_dqn",
    "demand_dqn",
)
LEARNED = ("vanilla_dqn", "demand_dqn")
DISPLAY = {
    "norebalance": "No rebalancing",
    "inventory_greedy": "Inventory greedy",
    "forecast_greedy": "Forecast greedy",
    "vanilla_dqn": "Vanilla DQN",
    "demand_dqn": "Demand-aware DQN",
}


def load_greedy(path: Path) -> GreedyPolicy:
    blob = torch.load(path, map_location="cpu", weights_only=False)
    agent = DQNAgent(
        obs_dim=int(blob["obs_dim"]),
        n_actions=int(blob["n_actions"]),
        hidden=int(blob["hidden"]),
        lr=1e-3,
        gamma=1.0,
        grad_clip=10.0,
    )
    agent.net.load_state_dict(blob["state_dict"])
    agent.net.eval()
    return GreedyPolicy(agent)


def build_policy(method: str, study: Study, cfg: Config, capacity: int, weights: Path | None = None):
    if method == "norebalance":
        return NoRebalance(), False
    if method == "inventory_greedy":
        return (
            InventoryGreedy(len(study.stations), capacity, cfg.daily_budget, cfg.move_batch),
            False,
        )
    if method == "forecast_greedy":
        return (
            ForecastGreedy(
                len(study.stations),
                capacity,
                cfg.daily_budget,
                cfg.move_batch,
                cfg.move_penalty,
                study.forecast_dep,
                study.forecast_arr,
                N_STEPS,
            ),
            False,
        )
    if weights is None:
        raise ValueError(f"{method} needs a weight file.")
    return load_greedy(weights), method == "demand_dqn"


def evaluate_method(
    study: Study,
    cfg: Config,
    method: str,
    split: str,
    seed: int,
    capacity: int | None = None,
    initial_bikes: int | None = None,
    weights: Path | None = None,
) -> list[dict]:
    cap = cfg.capacity if capacity is None else int(capacity)
    initial = cfg.initial_bikes if initial_bikes is None else int(initial_bikes)
    policy, include_forecast = build_policy(method, study, cfg, cap, weights)
    env = make_env(study, cfg, include_forecast=include_forecast, capacity=cap, initial_bikes=initial)
    rows = []
    for day in study.days[split]:
        summary = run_episode(env, day, policy)
        summary.update(method=method, seed=int(seed), split=split, capacity=cap, initial_bikes=initial)
        rows.append(summary)
    return rows


def _rate(numerator: float, denominator: float) -> float:
    if denominator == 0:
        return float("nan")
    return float(numerator / denominator)


def period_metrics(frame: pd.DataFrame, budget: int) -> dict:
    requests = float(frame["requests"].sum())
    unmet = float(frame["unmet"].sum())
    diversions = float(frame["diversions"].sum())
    successes = float(frame["successes"].sum())
    moves = float(frame["moves"].sum())
    bike_km = float(frame["bike_km"].sum())
    cost = float(frame["cost"].sum())
    days = int(len(frame))
    am_requests = float(frame["am_requests"].sum())
    am_unmet = float(frame["am_unmet"].sum())
    am_diversions = float(frame["am_diversions"].sum())
    am_successes = float(frame["am_successes"].sum())
    pm_requests = float(frame["pm_requests"].sum())
    pm_unmet = float(frame["pm_unmet"].sum())
    pm_diversions = float(frame["pm_diversions"].sum())
    pm_successes = float(frame["pm_successes"].sum())
    return {
        "days": days,
        "requests": requests,
        "unmet": unmet,
        "diversions": diversions,
        "successes": successes,
        "moves": moves,
        "bike_km": bike_km,
        "cost": cost,
        "service_per_100": _rate(100.0 * (unmet + diversions), requests),
        "unmet_rate": _rate(unmet, requests),
        "diversion_rate": _rate(diversions, successes),
        "mean_daily_moves": moves / days if days else float("nan"),
        "mean_daily_bike_km": bike_km / days if days else float("nan"),
        "mean_daily_cost": cost / days if days else float("nan"),
        "budget_utilization": _rate(moves, days * budget),
        "am_requests": am_requests,
        "am_service_per_100": _rate(100.0 * (am_unmet + am_diversions), am_requests),
        "am_unmet_rate": _rate(am_unmet, am_requests),
        "am_diversion_rate": _rate(am_diversions, am_successes),
        "pm_requests": pm_requests,
        "pm_service_per_100": _rate(100.0 * (pm_unmet + pm_diversions), pm_requests),
        "pm_unmet_rate": _rate(pm_unmet, pm_requests),
        "pm_diversion_rate": _rate(pm_diversions, pm_successes),
    }


METRIC_KEYS = (
    "service_per_100",
    "unmet_rate",
    "diversion_rate",
    "mean_daily_moves",
    "mean_daily_bike_km",
    "mean_daily_cost",
    "budget_utilization",
    "am_service_per_100",
    "am_unmet_rate",
    "am_diversion_rate",
    "pm_service_per_100",
    "pm_unmet_rate",
    "pm_diversion_rate",
)


def summarize(daily: pd.DataFrame, budget: int) -> pd.DataFrame:
    rows = []
    group_cols = ["split", "method", "capacity", "initial_bikes"]
    for keys, frame in daily.groupby(group_cols, sort=False):
        split, method, capacity, initial = keys
        per_seed = []
        for _seed, seed_frame in frame.groupby("seed", sort=True):
            per_seed.append(period_metrics(seed_frame, budget))
        record = {
            "split": split,
            "method": method,
            "capacity": int(capacity),
            "initial_bikes": int(initial),
            "n_seeds": int(frame["seed"].nunique()),
            "days": int(per_seed[0]["days"]),
            "requests": float(np.mean([item["requests"] for item in per_seed])),
            "unmet": float(np.mean([item["unmet"] for item in per_seed])),
            "diversions": float(np.mean([item["diversions"] for item in per_seed])),
            "successes": float(np.mean([item["successes"] for item in per_seed])),
        }
        for key in METRIC_KEYS:
            values = np.array([item[key] for item in per_seed], dtype=np.float64)
            record[key] = float(np.nanmean(values))
            if len(values) >= 2:
                record[f"{key}_sd"] = float(np.nanstd(values, ddof=1))
            else:
                record[f"{key}_sd"] = float("nan")
        record["am_requests"] = float(np.mean([item["am_requests"] for item in per_seed]))
        record["pm_requests"] = float(np.mean([item["pm_requests"] for item in per_seed]))
        rows.append(record)
    return pd.DataFrame(rows)


def _aligned_counts(frame: pd.DataFrame, method: str, dates: list[str], seeds: list[int]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    unmet = np.zeros((len(dates), len(seeds)), dtype=np.float64)
    diversions = np.zeros_like(unmet)
    requests = np.zeros_like(unmet)
    date_index = {day: index for index, day in enumerate(dates)}
    seed_index = {seed: index for index, seed in enumerate(seeds)}
    subset = frame[frame["method"] == method]
    for row in subset.itertuples(index=False):
        unmet[date_index[row.date], seed_index[int(row.seed)]] = row.unmet
        diversions[date_index[row.date], seed_index[int(row.seed)]] = row.diversions
        requests[date_index[row.date], seed_index[int(row.seed)]] = row.requests
    return unmet, diversions, requests


def _mean_rate(unmet: np.ndarray, diversions: np.ndarray, requests: np.ndarray, sample: np.ndarray) -> float:
    total_unmet = unmet[sample].sum(axis=0)
    total_diversions = diversions[sample].sum(axis=0)
    total_requests = requests[sample].sum(axis=0)
    rates = np.full(total_requests.shape, np.nan, dtype=np.float64)
    positive = total_requests > 0
    rates[positive] = 100.0 * (total_unmet[positive] + total_diversions[positive]) / total_requests[positive]
    if not np.any(positive):
        return float("nan")
    return float(np.mean(rates[positive]))


def bootstrap_differences(daily: pd.DataFrame, n_resamples: int, seed: int) -> pd.DataFrame:
    """Paired date bootstrap of demand-aware minus vanilla and demand-aware minus forecast greedy."""
    test = daily[daily["split"] == "test"].copy()
    if "capacity" in test.columns and test["capacity"].nunique() != 1:
        raise ValueError("Bootstrap expects one capacity. Pass the main test results only.")
    dates = sorted(test["date"].unique())
    learned_seeds = sorted(int(value) for value in test.loc[test["method"] == "demand_dqn", "seed"].unique())
    vanilla_seeds = sorted(int(value) for value in test.loc[test["method"] == "vanilla_dqn", "seed"].unique())
    if learned_seeds != vanilla_seeds:
        raise ValueError("Demand-aware and vanilla DQN must use the same seeds.")
    forecast_seeds = sorted(int(value) for value in test.loc[test["method"] == "forecast_greedy", "seed"].unique())
    cubes = {
        "demand_dqn": _aligned_counts(test, "demand_dqn", dates, learned_seeds),
        "vanilla_dqn": _aligned_counts(test, "vanilla_dqn", dates, vanilla_seeds),
        "forecast_greedy": _aligned_counts(test, "forecast_greedy", dates, forecast_seeds),
    }
    identity = np.arange(len(dates))
    rng = np.random.default_rng(seed)
    rows = []
    comparisons = (("demand_dqn", "vanilla_dqn"), ("demand_dqn", "forecast_greedy"))
    for left, right in comparisons:
        point = _mean_rate(*cubes[left], identity) - _mean_rate(*cubes[right], identity)
        draws = np.empty(n_resamples, dtype=np.float64)
        n_nan = 0
        for draw in range(n_resamples):
            sample = rng.integers(0, len(dates), size=len(dates))
            diff = _mean_rate(*cubes[left], sample) - _mean_rate(*cubes[right], sample)
            draws[draw] = diff
            if not np.isfinite(diff):
                n_nan += 1
        finite = draws[np.isfinite(draws)]
        low, high = np.quantile(finite, [0.025, 0.975]) if len(finite) else (float("nan"), float("nan"))
        rows.append(
            {
                "comparison": f"{left}_minus_{right}",
                "metric": "service_per_100",
                "point_estimate": point,
                "ci_low": float(low),
                "ci_high": float(high),
                "n_resamples": n_resamples,
                "n_finite": int(len(finite)),
                "n_nan": n_nan,
                "n_dates": len(dates),
                "n_seeds_left": len(learned_seeds) if left == "demand_dqn" else len(forecast_seeds),
                "n_seeds_right": len(vanilla_seeds) if right == "vanilla_dqn" else len(forecast_seeds),
                "bootstrap_seed": seed,
                "interval": "paired date percentile, mean across seeds inside each replicate",
            }
        )
    return pd.DataFrame(rows)


BLOCK_BOOTSTRAP_REPLICATES = 10_000
BLOCK_SIZE = 7


def _seed_mean_rate(frame: pd.DataFrame) -> float:
    rates = []
    for _, seed_frame in frame.groupby("seed", sort=False):
        requests = float(seed_frame["requests"].sum())
        if requests <= 0:
            continue
        problems = float(seed_frame["unmet"].sum()) + float(seed_frame["diversions"].sum())
        rates.append(100.0 * problems / requests)
    if not rates:
        return float("nan")
    return float(np.mean(rates))


def leave_one_date(daily: pd.DataFrame) -> pd.DataFrame:
    """October service rates and paired differences after dropping each date."""
    test = _one_capacity_test(daily)
    rows = []
    for day in sorted(test["date"].unique()):
        kept = test[test["date"] != day]
        record = {"date_omitted": day}
        for method in METHODS:
            record[method] = _seed_mean_rate(kept[kept["method"] == method])
        record["demand_minus_vanilla"] = record["demand_dqn"] - record["vanilla_dqn"]
        record["demand_minus_forecast"] = record["demand_dqn"] - record["forecast_greedy"]
        rows.append(record)
    return pd.DataFrame(rows)


def _block_indices(n_dates: int, n_resamples: int, block_size: int, seed: int) -> tuple[np.ndarray, int]:
    if n_dates < 1 or block_size < 1:
        raise ValueError("Block bootstrap needs a positive block size and at least one date.")
    n_blocks = int(np.ceil(n_dates / block_size))
    starts = np.random.default_rng(seed).integers(0, n_dates, size=(n_resamples, n_blocks))
    offsets = np.arange(block_size)
    blocks = (starts[:, :, None] + offsets) % n_dates
    return blocks.reshape(n_resamples, n_blocks * block_size)[:, :n_dates], n_blocks


def _sampled_rates(unmet: np.ndarray, diversions: np.ndarray, requests: np.ndarray, samples: np.ndarray) -> np.ndarray:
    total_requests = requests[samples].sum(axis=1)
    total_problems = unmet[samples].sum(axis=1) + diversions[samples].sum(axis=1)
    rates = np.full(total_requests.shape, np.nan, dtype=np.float64)
    positive = total_requests > 0
    rates[positive] = 100.0 * total_problems[positive] / total_requests[positive]
    return np.nanmean(rates, axis=1)


def block_bootstrap_differences(
    daily: pd.DataFrame,
    n_resamples: int = BLOCK_BOOTSTRAP_REPLICATES,
    seed: int = 0,
    block_size: int = BLOCK_SIZE,
) -> pd.DataFrame:
    """Paired differences from circular blocks of neighboring dates.

    Each replicate draws enough blocks to cover the month, with replacement.
    A block that passes the last date continues at the first, and only the
    leading month length is kept. Both comparisons share that date sample.
    """
    test = _one_capacity_test(daily)
    dates, cubes = _policy_cubes(test)
    samples, n_blocks = _block_indices(len(dates), n_resamples, block_size, seed)
    rows = []
    comparisons = (("demand_dqn", "vanilla_dqn"), ("demand_dqn", "forecast_greedy"))
    for left, right in comparisons:
        draws = _sampled_rates(*cubes[left], samples) - _sampled_rates(*cubes[right], samples)
        finite = draws[np.isfinite(draws)]
        low, high = np.quantile(finite, [0.025, 0.975]) if len(finite) else (float("nan"), float("nan"))
        point = _mean_rate(*cubes[left], np.arange(len(dates))) - _mean_rate(*cubes[right], np.arange(len(dates)))
        rows.append(
            {
                "comparison": f"{left}_minus_{right}",
                "metric": "service_per_100",
                "point_estimate": point,
                "ci_low": float(low),
                "ci_high": float(high),
                "n_resamples": n_resamples,
                "n_finite": int(len(finite)),
                "n_nan": int(np.size(draws) - len(finite)),
                "n_dates": len(dates),
                "n_seeds_left": cubes[left][0].shape[1],
                "n_seeds_right": cubes[right][0].shape[1],
                "bootstrap_seed": seed,
                "block_size": block_size,
                "n_blocks": n_blocks,
                "interval": "circular block percentile, shared dates, mean across seeds inside each replicate",
            }
        )
    return pd.DataFrame(rows)


def collect_remaining_budget(study: Study, cfg: Config) -> pd.DataFrame:
    """Moves left at each weekday decision for the three policies in the budget figure."""
    jobs: list[tuple[str, int, Path | None]] = [("forecast_greedy", -1, None)]
    for method in LEARNED:
        for seed in cfg.seeds:
            jobs.append((method, int(seed), cfg.results_dir / "models" / f"{method}_seed{seed}.pt"))
    rows = []
    for method, seed, weights in jobs:
        policy, include_forecast = build_policy(method, study, cfg, cfg.capacity, weights)
        env = make_env(study, cfg, include_forecast=include_forecast)
        for day in study.days["test"]:
            if not day.is_weekday:
                continue
            for step, budget in enumerate(decision_budgets(env, day, policy)):
                rows.append(
                    {
                        "method": method,
                        "seed": seed,
                        "date": day.date.isoformat(),
                        "step": step,
                        "minute": 6 * 60 + step * 30,
                        "budget": int(budget),
                    }
                )
    return pd.DataFrame(rows)


def _one_capacity_test(daily: pd.DataFrame) -> pd.DataFrame:
    test = daily[daily["split"] == "test"].copy()
    if "capacity" in test.columns and test["capacity"].nunique() != 1:
        raise ValueError("This comparison expects one capacity. Pass the main test results only.")
    if test.empty:
        raise ValueError("No test rows to compare.")
    return test


def _policy_cubes(test: pd.DataFrame):
    dates = sorted(test["date"].unique())
    learned_seeds = sorted(int(value) for value in test.loc[test["method"] == "demand_dqn", "seed"].unique())
    vanilla_seeds = sorted(int(value) for value in test.loc[test["method"] == "vanilla_dqn", "seed"].unique())
    if learned_seeds != vanilla_seeds:
        raise ValueError("Demand-aware and vanilla DQN must use the same seeds.")
    forecast_seeds = sorted(int(value) for value in test.loc[test["method"] == "forecast_greedy", "seed"].unique())
    cubes = {
        "demand_dqn": _aligned_counts(test, "demand_dqn", dates, learned_seeds),
        "vanilla_dqn": _aligned_counts(test, "vanilla_dqn", dates, vanilla_seeds),
        "forecast_greedy": _aligned_counts(test, "forecast_greedy", dates, forecast_seeds),
    }
    return dates, cubes


def demand_thresholds(study: Study) -> tuple[float, float]:
    counts = np.array([day.n_requests for day in study.days["train"]], dtype=np.float64)
    low, high = np.quantile(counts, [1.0 / 3.0, 2.0 / 3.0])
    return float(low), float(high)


def label_demand(count: int, low: float, high: float) -> str:
    if count <= low:
        return "low"
    if count <= high:
        return "medium"
    return "high"


def summarize_demand_groups(daily: pd.DataFrame, study: Study, budget: int) -> pd.DataFrame:
    low, high = demand_thresholds(study)
    test = daily[daily["split"] == "test"].copy()
    labels = test["requests"].map(lambda count: label_demand(int(count), low, high))
    by_date = test.assign(demand_group=labels).groupby("date")["demand_group"].nunique()
    if int(by_date.max()) != 1:
        raise AssertionError("A test date received more than one demand label.")
    test = test.assign(demand_group=labels)
    rows = []
    for group in ("low", "medium", "high"):
        subset = test[test["demand_group"] == group]
        n_days = int(subset["date"].nunique()) if len(subset) else 0
        if n_days == 0:
            for method in METHODS:
                rows.append(
                    {
                        "demand_group": group,
                        "method": method,
                        "n_days": 0,
                        "service_per_100": float("nan"),
                        "service_per_100_sd": float("nan"),
                        "mean_daily_cost": float("nan"),
                        "mean_daily_cost_sd": float("nan"),
                        "threshold_low": low,
                        "threshold_high": high,
                    }
                )
            continue
        summary = summarize(subset, budget)
        for _, record in summary.iterrows():
            rows.append(
                {
                    "demand_group": group,
                    "method": record["method"],
                    "n_days": n_days,
                    "n_seeds": int(record["n_seeds"]),
                    "service_per_100": record["service_per_100"],
                    "service_per_100_sd": record["service_per_100_sd"],
                    "mean_daily_cost": record["mean_daily_cost"],
                    "mean_daily_cost_sd": record["mean_daily_cost_sd"],
                    "requests": record["requests"],
                    "threshold_low": low,
                    "threshold_high": high,
                }
            )
    payload = pd.DataFrame(rows)
    payload.attrs["threshold_low"] = low
    payload.attrs["threshold_high"] = high
    return payload


def save_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

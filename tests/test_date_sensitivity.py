"""Date checks that do not require the raw trip archives."""

import pickle
from pathlib import Path

import pandas as pd
import pytest

from bike_rebalancing.config import load_config
from bike_rebalancing.evaluate import (
    BLOCK_BOOTSTRAP_REPLICATES,
    block_bootstrap_differences,
    collect_remaining_budget,
    leave_one_date,
)

ROOT = Path(__file__).resolve().parents[1]
DAILY = ROOT / "results" / "daily_results.csv"
STUDY = ROOT / "data" / "processed" / "study.pkl"
WEIGHTS = ROOT / "results" / "models" / "vanilla_dqn_seed0.pt"


def _october() -> pd.DataFrame:
    daily = pd.read_csv(DAILY)
    october = daily[(daily["split"] == "test") & (daily["capacity"] == 20)].copy()
    return october


def test_october_table_has_one_row_per_policy_seed_and_date():
    october = _october()
    assert len(october) == 403
    assert october.groupby(["method", "seed", "date"]).size().max() == 1


def test_leaving_out_one_date_keeps_the_reported_ranges():
    omitted = leave_one_date(_october())
    vanilla = omitted["demand_minus_vanilla"]
    forecast = omitted["demand_minus_forecast"]
    assert round(float(vanilla.min()), 2) == 1.14
    assert round(float(vanilla.max()), 2) == 1.46
    assert round(float(forecast.min()), 2) == 2.85
    assert round(float(forecast.max()), 2) == 3.37
    october4 = omitted[omitted["date_omitted"] == "2025-10-04"].iloc[0]
    assert round(float(october4["demand_dqn"]), 2) == 6.54
    assert round(float(october4["inventory_greedy"]), 2) == 6.63


def test_circular_block_bootstrap_matches_the_reported_intervals():
    blocked = block_bootstrap_differences(_october(), BLOCK_BOOTSTRAP_REPLICATES, seed=0)
    by_name = blocked.set_index("comparison")
    vanilla = by_name.loc["demand_dqn_minus_vanilla_dqn"]
    forecast = by_name.loc["demand_dqn_minus_forecast_greedy"]
    assert int(vanilla["n_blocks"]) == 5
    assert int(vanilla["n_dates"]) == 31
    assert round(float(vanilla["ci_low"]), 2) == 0.76
    assert round(float(vanilla["ci_high"]), 2) == 1.96
    assert round(float(forecast["ci_low"]), 2) == 1.96
    assert round(float(forecast["ci_high"]), 2) == 4.47


@pytest.mark.skipif(
    not STUDY.exists() or not WEIGHTS.exists(),
    reason="The study cache or the frozen checkpoints are not present.",
)
def test_weekday_budget_at_1600_matches_the_report():
    cfg = load_config(ROOT / "configs" / "default.yaml")
    cfg.raw_dir = (ROOT / cfg.raw_dir).resolve()
    cfg.processed_dir = (ROOT / cfg.processed_dir).resolve()
    cfg.results_dir = (ROOT / cfg.results_dir).resolve()
    with STUDY.open("rb") as handle:
        study = pickle.load(handle)
    budget = collect_remaining_budget(study, cfg)
    at_sixteen = budget[budget["minute"] == 16 * 60].groupby("method")["budget"].mean()
    assert round(float(at_sixteen["demand_dqn"]), 2) == 1.01
    assert round(float(at_sixteen["vanilla_dqn"]), 2) == 3.06
    assert round(float(at_sixteen["forecast_greedy"]), 2) == 11.91
    assert budget["date"].nunique() == 23

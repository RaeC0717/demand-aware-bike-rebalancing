"""Acceptance checks against the local Citi Bike archives.

The expected May counts and the no-rebalance totals are recomputed from the
zip files. They are checks, not a source of synthetic trips.
"""

import hashlib
import zipfile
from pathlib import Path

import pandas as pd
import pytest

from bike_rebalancing.config import load_config
from bike_rebalancing.constants import (
    REFERENCE_MAY_COLS,
    REFERENCE_MAY_JC,
    REFERENCE_MAY_ROWS,
    REFERENCE_SHA256,
)
from bike_rebalancing.env import BikeEnv
from bike_rebalancing.policies import NoRebalance
from bike_rebalancing.study import build_study
from bike_rebalancing.trips import prepare_corpus

ROOT = Path(__file__).resolve().parents[1]
MAY = ROOT / "data" / "raw" / "JC-202505-citibike-tripdata.csv.zip"


pytestmark = pytest.mark.skipif(not MAY.exists(), reason="Local May archive is not in data/raw.")


def test_may_zip_is_counted_independently_of_the_study_filters():
    digest = hashlib.sha256(MAY.read_bytes()).hexdigest()
    assert digest == REFERENCE_SHA256[MAY.name]
    with zipfile.ZipFile(MAY) as archive:
        assert archive.testzip() is None
        names = [name for name in archive.namelist() if name.endswith(".csv") and not name.startswith("__MACOSX")]
        assert names == ["JC-202505-citibike-tripdata.csv"]
        frame = pd.read_csv(archive.open(names[0]), dtype=str)
    assert frame.shape == (REFERENCE_MAY_ROWS, REFERENCE_MAY_COLS)
    start = frame["start_station_id"].fillna("").str.strip()
    end = frame["end_station_id"].fillna("").str.strip()
    assert int((start.str.startswith("JC") & end.str.startswith("JC")).sum()) == REFERENCE_MAY_JC


def test_training_no_rebalance_matches_the_recomputed_reference():
    cfg = load_config(ROOT / "configs" / "default.yaml")
    cfg.raw_dir = ROOT / "data" / "raw"
    corpus, infos, _funnel = prepare_corpus(cfg.raw_dir, cfg.min_duration_sec, cfg.max_duration_sec)
    may = next(info for info in infos if info["filename"].startswith("JC-202505"))
    assert may["n_rows"] == REFERENCE_MAY_ROWS
    assert may["n_jc_both"] == REFERENCE_MAY_JC
    study = build_study(corpus, cfg)
    assert study.meta["stations_rank_order"] == [
        "JC115",
        "JC009",
        "JC109",
        "JC116",
        "JC013",
        "JC066",
        "JC014",
        "JC052",
    ]
    assert study.meta["retention"]["train"]["internal"] == 17466
    assert study.meta["retention"]["val"]["internal"] == 4469
    assert study.meta["retention"]["test"]["internal"] == 3852
    assert study.meta["directed_pairs_train"] == 56
    env = BikeEnv(
        study.stations,
        study.dist_km,
        study.forecast_dep,
        study.forecast_arr,
        capacity=20,
        initial_bikes=10,
        daily_budget=20,
        move_penalty=0.1,
    )
    policy = NoRebalance()
    unmet = diversions = successes = requests = 0
    for day in study.days["train"]:
        obs, mask = env.reset(day)
        done = False
        info = {}
        while not done:
            obs, _reward, done, info, mask = env.step(policy.act(obs, mask))
        summary = info["summary"]
        unmet += summary["unmet"]
        diversions += summary["diversions"]
        successes += summary["successes"]
        requests += summary["requests"]
    assert requests == 17466
    assert successes == 16557
    assert unmet == 909
    assert diversions == 1296

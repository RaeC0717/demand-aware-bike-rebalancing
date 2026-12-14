"""Reproducible stages: audit, study cache, smoke, training, evaluation, figures."""

from __future__ import annotations

import argparse
import hashlib
import json
import pickle
import platform
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from bike_rebalancing import __version__
from bike_rebalancing.audit import may_acceptance_ok, write_audit_markdown, write_manifest
from bike_rebalancing.config import Config, load_config
from bike_rebalancing.constants import N_STEPS, ZIP_NAMES
from bike_rebalancing.evaluate import (
    BLOCK_BOOTSTRAP_REPLICATES,
    METHODS,
    block_bootstrap_differences,
    bootstrap_differences,
    collect_remaining_budget,
    evaluate_method,
    leave_one_date,
    summarize,
    summarize_demand_groups,
)
from bike_rebalancing.plots import (
    plot_capacity,
    plot_commute,
    plot_demand_groups,
    plot_flow,
    plot_hourly,
    plot_learning,
    plot_remaining_budget,
    plot_service_cost,
)
from bike_rebalancing.study import Study, build_study
from bike_rebalancing.train import train_dqn
from bike_rebalancing.trips import prepare_corpus, sha256_file

ROOT = Path(__file__).resolve().parents[2]


def _repo_path(path: Path) -> str:
    try:
        return path.resolve().relative_to(ROOT).as_posix()
    except ValueError:
        return path.as_posix()


def _stamp(cfg: Config) -> str:
    payload = {
        "preprocess_version": cfg.preprocess_version,
        "files": {name: sha256_file(cfg.raw_dir / name) for name in ZIP_NAMES},
        "train": [cfg.train_start.isoformat(), cfg.train_end.isoformat()],
        "val": [cfg.val_start.isoformat(), cfg.val_end.isoformat()],
        "test": [cfg.test_start.isoformat(), cfg.test_end.isoformat()],
        "n_stations": cfg.n_stations,
        "min_duration_sec": cfg.min_duration_sec,
        "max_duration_sec": cfg.max_duration_sec,
        "earth_radius_km": cfg.earth_radius_km,
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def _study_sections(study: Study, diagnostic: dict | None) -> list[str]:
    retention = study.meta["retention"]
    lines = [
        "## Study sample",
        "",
        "Stations are ranked by training-period departures plus arrivals. Ties take the station id in ascending order. The first 8 are kept, then checked for isolated stations.",
        f"Replacements: {study.meta['replacement_count']}.",
        "",
        "| Activity rank | Station id | Name | Departures | Arrivals | Total | Latitude | Longitude |",
        "|---:|---|---|---:|---:|---:|---:|---:|",
    ]
    ranked = {row.station_id: row for row in study.rank_table.itertuples(index=False)}
    order = study.meta["stations_rank_order"]
    index = {station_id: i for i, station_id in enumerate(study.stations)}
    for station_id in order:
        row = ranked[station_id]
        lat, lon = study.coords[index[station_id]]
        lines.append(
            f"| {int(row.rank)} | {station_id} | {study.station_names[station_id]} | "
            f"{int(row.departures)} | {int(row.arrivals)} | {int(row.activity)} | {lat:.6f} | {lon:.6f} |"
        )
    lines += [
        "",
        "The observation vector orders stations by id so that distance ties and action indices stay fixed. The table above is the activity ranking.",
        f"Directed station pairs in the training window: {study.meta['directed_pairs_train']} / {study.meta['possible_directed_pairs']}.",
        "",
        "| Window | Calendar days | Eligible city trips | Internal trips | Retention | Days with an internal request |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    labels = {"train": "Train, May–August", "val": "Validation, September", "test": "Test, October"}
    for split in ("train", "val", "test"):
        item = retention[split]
        ratio = item["retention"]
        lines.append(
            f"| {labels[split]} | {item['calendar_days']} | {item['city_eligible']:,} | "
            f"{item['internal']:,} | {ratio:.1%} | {item['days_with_internal_requests']} |"
        )
    grove = study.commute[
        (study.commute["sample"] == "city_eligible_train")
        & (study.commute["station_id"] == "JC115")
        & (study.commute["period"] == "am_0700_1000")
    ]
    if len(grove):
        lines += [
            "",
            "Weekday peaks are half-open. In the training city sample, Grove St PATH (JC115) has "
            f"{int(grove.iloc[0]['departures'])} departures and {int(grove.iloc[0]['arrivals'])} arrivals "
            "on Monday–Friday in [07:00, 10:00). Departures use started_at and arrivals use ended_at.",
        ]
    lines += [
        "",
        "Coordinates are the median training-period start latitude and longitude at each station. Distance is great-circle distance. The nearest free dock does not depend on the Earth radius; the radius only scales bike-kilometres.",
        f"Name conflicts in the training city sample: {study.meta['name_conflicts_train_city']['station_ids_with_multiple_start_names']} station ids with more than one start name, "
        f"{study.meta['name_conflicts_train_city']['start_names_with_multiple_ids']} start names with more than one station id.",
        "",
        "Dropping trips that leave the eight stations, last longer than 60 minutes, or start at or after 22:00 also drops the dock time those trips would have used. Resetting every morning to half full removes overnight imbalance.",
        "The file contains completed trips only, so riders who found an empty dock are absent. Bike types are pooled.",
        "",
    ]
    if study.replacement_notes:
        lines.append("Isolated-station replacements:")
        lines.append("")
        for note in study.replacement_notes:
            lines.append(f"- Removed {note['removed']}, inserted {note['inserted']}: {note['reason']}.")
        lines.append("")
    if diagnostic is not None:
        lines += [
            "## No-rebalancing replay (training window)",
            "",
            "At 06:00 each station starts with 10 bikes and 20 docks, and no bikes are moved. A request and its return stay on the departure day. The same timestamp returns a bike before it rents one.",
            f"Requests {int(diagnostic['requests']):,}, successful starts {int(diagnostic['successes']):,}, "
            f"unmet {int(diagnostic['unmet']):,}, full-dock diversions {int(diagnostic['diversions']):,}, "
            f"{diagnostic['service_per_100']:.2f} service problems per 100 requests.",
            "This is a training-window simulation used to check that a rebalancing problem exists. It is not a test result.",
            "",
        ]
    return lines


def ensure_study(cfg: Config) -> tuple[Study, list[dict], dict]:
    cfg.processed_dir.mkdir(parents=True, exist_ok=True)
    stamp = _stamp(cfg)
    stamp_path = cfg.processed_dir / "stamp.txt"
    study_path = cfg.processed_dir / "study.pkl"
    meta_path = cfg.processed_dir / "audit_inputs.json"
    if stamp_path.exists() and study_path.exists() and meta_path.exists() and stamp_path.read_text(encoding="utf-8").strip() == stamp:
        with study_path.open("rb") as handle:
            study = pickle.load(handle)
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        print("Using the cached audit and station sample.")
        return study, meta["infos"], meta["funnel"]
    print("Reading local zip files and rebuilding the sample.")
    corpus, infos, funnel = prepare_corpus(cfg.raw_dir, cfg.min_duration_sec, cfg.max_duration_sec)
    if not may_acceptance_ok(infos):
        write_manifest(infos, ROOT / "data" / "data_manifest.csv")
        write_audit_markdown(infos, funnel, ROOT / "data" / "data_audit.md")
        raise SystemExit("May archive does not match the acceptance counts. Wrote data/data_audit.md. Check the parser before training.")
    study = build_study(corpus, cfg)
    with study_path.open("wb") as handle:
        pickle.dump(study, handle, protocol=pickle.HIGHEST_PROTOCOL)
    meta_path.write_text(json.dumps({"infos": infos, "funnel": funnel}, ensure_ascii=False), encoding="utf-8")
    stamp_path.write_text(stamp + "\n", encoding="utf-8")
    return study, infos, funnel


def export_study_tables(study: Study, results: Path) -> None:
    results.mkdir(parents=True, exist_ok=True)
    index = {station_id: i for i, station_id in enumerate(study.stations)}
    rows = []
    for station_id in study.meta["stations_rank_order"]:
        ranked = study.rank_table.set_index("station_id").loc[station_id]
        rows.append(
            {
                "station_id": station_id,
                "station_name": study.station_names[station_id],
                "activity_rank": int(ranked["rank"]),
                "departures": int(ranked["departures"]),
                "arrivals": int(ranked["arrivals"]),
                "activity": int(ranked["activity"]),
                "canonical_index": index[station_id],
                "lat": study.coords[index[station_id], 0],
                "lon": study.coords[index[station_id], 1],
                "coord_source": study.coord_source[station_id],
            }
        )
    pd.DataFrame(rows).to_csv(results / "stations.csv", index=False)
    study.rank_table.to_csv(results / "station_activity_train.csv", index=False)
    flow = pd.DataFrame(study.flow_matrix, index=study.stations, columns=study.stations)
    flow.to_csv(results / "flow_matrix_train.csv")
    study.hourly.to_csv(results / "hourly_flows.csv", index=False)
    study.commute.to_csv(results / "commute_net_flow.csv", index=False)
    forecast_rows = []
    for day_type, label in ((0, "weekday"), (1, "weekend")):
        denom = study.n_weekday if day_type == 0 else study.n_weekend
        for station_index, station_id in enumerate(study.stations):
            for slot in range(N_STEPS):
                minute = 6 * 60 + slot * 30
                forecast_rows.append(
                    {
                        "day_type": label,
                        "station_id": station_id,
                        "slot": slot,
                        "slot_start": f"{minute // 60:02d}:{minute % 60:02d}",
                        "mean_departures": study.forecast_dep[day_type, station_index, slot],
                        "mean_arrivals": study.forecast_arr[day_type, station_index, slot],
                        "n_days": denom,
                    }
                )
    pd.DataFrame(forecast_rows).to_csv(results / "forecast_train.csv", index=False)
    request_rows = []
    for split, days in study.days.items():
        for day in days:
            request_rows.append(
                {"split": split, "date": day.date.isoformat(), "is_weekday": day.is_weekday, "requests": day.n_requests}
            )
    pd.DataFrame(request_rows).to_csv(results / "daily_request_counts.csv", index=False)


def _write_versions(cfg: Config, results: Path) -> None:
    import numpy
    import pandas
    payload = {
        "project_version": __version__,
        "python": sys.version,
        "platform": platform.platform(),
        "numpy": numpy.__version__,
        "pandas": pandas.__version__,
        "torch": torch.__version__,
        "device": "cpu",
        "torch_threads": torch.get_num_threads(),
        "capacity": cfg.capacity,
        "initial_bikes": cfg.initial_bikes,
        "daily_budget": cfg.daily_budget,
        "move_batch": cfg.move_batch,
        "move_penalty": cfg.move_penalty,
        "gamma": cfg.gamma,
        "hidden": cfg.hidden,
        "lr": cfg.lr,
        "replay_capacity": cfg.replay_capacity,
        "batch_size": cfg.batch_size,
        "warmup_steps": cfg.warmup_steps,
        "update_every": cfg.update_every,
        "target_every": cfg.target_every,
        "grad_clip": cfg.grad_clip,
        "eps_start": cfg.eps_start,
        "eps_end": cfg.eps_end,
        "eps_decay_frac": cfg.eps_decay_frac,
        "episodes": cfg.episodes,
        "val_every": cfg.val_every,
        "seeds": cfg.seeds,
        "bootstrap_samples": cfg.bootstrap_samples,
        "bootstrap_seed": cfg.bootstrap_seed,
        "capacities": cfg.capacities,
        "earth_radius_km": cfg.earth_radius_km,
        "n_steps": N_STEPS,
    }
    results.mkdir(parents=True, exist_ok=True)
    (results / "hyperparameters.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")


def stage_audit(cfg: Config) -> None:
    study, infos, funnel = ensure_study(cfg)
    diagnostic_path = cfg.results_dir / "no_rebalance_train.json"
    diagnostic = json.loads(diagnostic_path.read_text(encoding="utf-8")) if diagnostic_path.exists() else None
    write_manifest(infos, ROOT / "data" / "data_manifest.csv")
    write_audit_markdown(infos, funnel, ROOT / "data" / "data_audit.md", _study_sections(study, diagnostic))
    export_study_tables(study, cfg.results_dir)
    print(
        "Audit complete."
        f" Internal trips: train {study.meta['retention']['train']['internal']},"
        f" validation {study.meta['retention']['val']['internal']},"
        f" test {study.meta['retention']['test']['internal']}."
    )


def stage_baseline(cfg: Config) -> None:
    study, infos, funnel = ensure_study(cfg)
    print("Replaying the training window with no rebalancing.")
    rows = evaluate_method(study, cfg, "norebalance", "train", seed=-1)
    frame = pd.DataFrame(rows)
    requests = int(frame["requests"].sum())
    unmet = int(frame["unmet"].sum())
    diversions = int(frame["diversions"].sum())
    successes = int(frame["successes"].sum())
    diagnostic = {
        "requests": requests,
        "unmet": unmet,
        "diversions": diversions,
        "successes": successes,
        "service_per_100": 100.0 * (unmet + diversions) / requests,
        "days": int(len(frame)),
    }
    cfg.results_dir.mkdir(parents=True, exist_ok=True)
    (cfg.results_dir / "no_rebalance_train.json").write_text(json.dumps(diagnostic, indent=2), encoding="utf-8")
    frame.to_csv(cfg.results_dir / "no_rebalance_train_daily.csv", index=False)
    write_manifest(infos, ROOT / "data" / "data_manifest.csv")
    write_audit_markdown(infos, funnel, ROOT / "data" / "data_audit.md", _study_sections(study, diagnostic))
    print(
        f"Training window, no rebalancing: unmet {unmet}, diversions {diversions}, "
        f"{diagnostic['service_per_100']:.2f} service problems per 100 requests."
    )


def stage_test() -> None:
    print("Running unit tests.")
    subprocess.run([sys.executable, "-m", "pytest"], cwd=ROOT, check=True)


def stage_smoke(cfg: Config) -> None:
    study, _, _ = ensure_study(cfg)
    print("Running a 20-episode smoke test and repeating vanilla DQN to check the seed.")
    first = cfg.results_dir / "smoke" / "first"
    second = cfg.results_dir / "smoke" / "second"
    for model in ("vanilla_dqn", "demand_dqn"):
        train_dqn(study, cfg, model, cfg.smoke_seed, first, episodes=cfg.smoke_episodes, val_every=10, resume=True)
    train_dqn(study, cfg, "vanilla_dqn", cfg.smoke_seed, second, episodes=cfg.smoke_episodes, val_every=10, resume=False)
    left = pd.read_csv(first / "logs" / f"vanilla_dqn_seed{cfg.smoke_seed}.csv")
    right = pd.read_csv(second / "logs" / f"vanilla_dqn_seed{cfg.smoke_seed}.csv")
    if not np.allclose(left["train_cost"], right["train_cost"]):
        raise SystemExit("The two 20-episode smoke runs disagree on cost for the same seed.")
    a = torch.load(first / "models" / f"vanilla_dqn_seed{cfg.smoke_seed}.pt", map_location="cpu", weights_only=False)
    b = torch.load(second / "models" / f"vanilla_dqn_seed{cfg.smoke_seed}.pt", map_location="cpu", weights_only=False)
    for key, value in a["state_dict"].items():
        if not torch.equal(value, b["state_dict"][key]):
            raise SystemExit(f"Weights disagree for the same seed: {key}")
    print("Smoke run finished. Repeated cost and weights match.")


def stage_train(cfg: Config) -> None:
    study, _, _ = ensure_study(cfg)
    _write_versions(cfg, cfg.results_dir)
    runs = []
    for seed in cfg.seeds:
        pair = {}
        for model in ("vanilla_dqn", "demand_dqn"):
            started = time.time()
            print(f"Training {model}, seed {seed}.")
            result = train_dqn(study, cfg, model, seed, cfg.results_dir, resume=True)
            result["seconds"] = time.time() - started
            pair[model] = result
            print(
                f"Finished {model} seed {seed}: validation cost {result['best_val_mean_daily_cost']:.4f}, "
                f"checkpoint episode {result['best_episode']}, {result['seconds']:.1f}s."
            )
        if pair["vanilla_dqn"]["optimizer_steps"] != pair["demand_dqn"]["optimizer_steps"]:
            raise SystemExit("The two DQN runs have different optimizer step counts.")
        left = np.load(cfg.results_dir / "day_indices" / f"seed{seed}.npy")
        from bike_rebalancing.train import training_day_indices

        expected = training_day_indices(seed, len(study.days["train"]), cfg.episodes)
        if not np.array_equal(left, expected):
            raise SystemExit("The training-day sequence does not match the seed.")
        runs.append(pair)
    (cfg.results_dir / "training_runs.json").write_text(json.dumps(runs, indent=2), encoding="utf-8")


def _collect(study: Study, cfg: Config, split: str, capacity: int, initial: int) -> list[dict]:
    rows: list[dict] = []
    for method in ("norebalance", "inventory_greedy", "forecast_greedy"):
        rows.extend(
            evaluate_method(study, cfg, method, split, seed=-1, capacity=capacity, initial_bikes=initial)
        )
    for method in ("vanilla_dqn", "demand_dqn"):
        for seed in cfg.seeds:
            weights = cfg.results_dir / "models" / f"{method}_seed{seed}.pt"
            if not weights.exists():
                raise FileNotFoundError(weights)
            rows.extend(
                evaluate_method(
                    study,
                    cfg,
                    method,
                    split,
                    seed=seed,
                    capacity=capacity,
                    initial_bikes=initial,
                    weights=weights,
                )
            )
    return rows


def stage_eval(cfg: Config) -> None:
    study, _, _ = ensure_study(cfg)
    print("Evaluating train, validation, and test. Test weights were locked by validation cost.")
    rows = []
    for split in ("train", "val", "test"):
        rows.extend(_collect(study, cfg, split, cfg.capacity, cfg.initial_bikes))
    daily = pd.DataFrame(rows)
    daily.to_csv(cfg.results_dir / "daily_results.csv", index=False)
    summary = summarize(daily, cfg.daily_budget)
    summary.to_csv(cfg.results_dir / "summary.csv", index=False)
    test_daily = daily[(daily["split"] == "test") & (daily["capacity"] == cfg.capacity)]
    bootstrap = bootstrap_differences(test_daily, cfg.bootstrap_samples, cfg.bootstrap_seed)
    bootstrap.to_csv(cfg.results_dir / "bootstrap_ci.csv", index=False)
    omitted = leave_one_date(test_daily)
    omitted.to_csv(cfg.results_dir / "leave_one_date.csv", index=False)
    blocked = block_bootstrap_differences(test_daily, BLOCK_BOOTSTRAP_REPLICATES, cfg.bootstrap_seed)
    blocked.to_csv(cfg.results_dir / "bootstrap_block.csv", index=False)
    budget = collect_remaining_budget(study, cfg)
    budget.to_csv(cfg.results_dir / "remaining_budget.csv", index=False)
    at_sixteen = budget[budget["minute"] == 16 * 60].groupby("method")["budget"].mean()
    print(
        "Weekday moves left at 16:00: "
        + ", ".join(f"{method} {at_sixteen[method]:.2f}" for method in ("forecast_greedy", "vanilla_dqn", "demand_dqn"))
    )
    groups = summarize_demand_groups(test_daily, study, cfg.daily_budget)
    groups.to_csv(cfg.results_dir / "demand_groups.csv", index=False)
    print("Running the dock-capacity transfer test.")
    sensitive = []
    for capacity in cfg.capacities:
        initial = capacity // 2
        sensitive.extend(_collect(study, cfg, "test", capacity, initial))
    sensitive_daily = pd.DataFrame(sensitive)
    sensitive_daily.to_csv(cfg.results_dir / "capacity_sensitivity_daily.csv", index=False)
    sensitive_summary = summarize(sensitive_daily, cfg.daily_budget)
    sensitive_summary.to_csv(cfg.results_dir / "capacity_sensitivity.csv", index=False)
    model_paths = []
    for method in ("vanilla_dqn", "demand_dqn"):
        for seed in cfg.seeds:
            path = cfg.results_dir / "models" / f"{method}_seed{seed}.pt"
            blob = torch.load(path, map_location="cpu", weights_only=False)
            model_paths.append(
                {
                    "method": method,
                    "seed": seed,
                    "path": _repo_path(path),
                    "selected_episode": blob["episode"],
                    "val_mean_daily_cost": blob["val_mean_daily_cost"],
                }
            )
    (cfg.results_dir / "model_paths.json").write_text(json.dumps(model_paths, indent=2), encoding="utf-8")
    print("Evaluation tables written to results/.")


def stage_plots(cfg: Config) -> None:
    study, _, _ = ensure_study(cfg)
    figures = cfg.results_dir / "figures"
    plot_hourly(study.hourly, figures / "hourly_flows.png")
    plot_commute(study.commute, figures / "commute_net_flow.png")
    plot_flow(study.stations, study.flow_matrix, figures / "flow_matrix.png")
    plot_learning(cfg.results_dir / "logs", figures / "learning_curves.png")
    summary = pd.read_csv(cfg.results_dir / "summary.csv")
    main = summary[summary["capacity"] == cfg.capacity]
    plot_service_cost(main, figures / "service_and_move_cost.png")
    plot_demand_groups(pd.read_csv(cfg.results_dir / "demand_groups.csv"), figures / "demand_groups.png")
    plot_capacity(pd.read_csv(cfg.results_dir / "capacity_sensitivity.csv"), figures / "capacity_sensitivity.png")
    plot_remaining_budget(pd.read_csv(cfg.results_dir / "remaining_budget.csv"), figures / "remaining_budget.png")
    print(f"Figures written to {figures}.")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Run the Jersey City rebalancing study.")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument(
        "--stage",
        default="all",
        choices=["audit", "baseline", "test", "smoke", "train", "eval", "plots", "all"],
    )
    args = parser.parse_args(argv)
    cfg = load_config(ROOT / args.config if not Path(args.config).is_absolute() else args.config)
    cfg.raw_dir = (ROOT / cfg.raw_dir).resolve()
    cfg.processed_dir = (ROOT / cfg.processed_dir).resolve()
    cfg.results_dir = (ROOT / cfg.results_dir).resolve()
    stages = {
        "audit": stage_audit,
        "baseline": stage_baseline,
        "test": lambda _cfg: stage_test(),
        "smoke": stage_smoke,
        "train": stage_train,
        "eval": stage_eval,
        "plots": stage_plots,
    }
    order = ["audit", "baseline", "test", "smoke", "train", "eval", "plots"] if args.stage == "all" else [args.stage]
    for name in order:
        print(f"== {name} ==")
        stages[name](cfg)


if __name__ == "__main__":
    main()

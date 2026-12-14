"""Figures for the rebalancing study. Axis text states the unit."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from bike_rebalancing.evaluate import DISPLAY, METHODS

ERROR_NOTE = "Error bars are the sample standard deviation across training seeds. Deterministic baselines have no seed dispersion."


def _finish(fig: plt.Figure, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_hourly(hourly: pd.DataFrame, path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.0), sharey=False)
    titles = {
        "city_eligible_train": "Eligible Jersey City trips",
        "internal_train": "Eight-station internal trips",
    }
    for axis, sample in zip(axes, ("city_eligible_train", "internal_train")):
        frame = hourly[hourly["sample"] == sample]
        axis.plot(frame["hour"], frame["departures"], marker="o", label="Departures (started_at)")
        axis.plot(frame["hour"], frame["arrivals"], marker="o", label="Arrivals (ended_at)")
        axis.set_title(titles[sample])
        axis.set_xlabel("Hour of day (local time)")
        axis.set_ylabel("Trip count over the training window")
        axis.set_xticks(range(0, 24, 2))
        axis.legend(fontsize=8)
        axis.axvspan(6, 22, color="0.85", zorder=0)
    fig.suptitle("Training-period hourly rentals and returns")
    _finish(fig, path)


def plot_commute(commute: pd.DataFrame, path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2), sharey=False)
    samples = (
        ("city_eligible_train", "Eligible city trips"),
        ("internal_train", "Eight-station trips"),
    )
    periods = ("am_0700_1000", "pm_1600_1900")
    labels = ("Weekday 07:00-10:00", "Weekday 16:00-19:00")
    for axis, (sample, title) in zip(axes, samples):
        frame = commute[commute["sample"] == sample]
        stations = list(dict.fromkeys(frame["station_id"]))
        x = np.arange(len(stations))
        width = 0.38
        for offset, period, label in ((-width / 2, periods[0], labels[0]), (width / 2, periods[1], labels[1])):
            values = [int(frame[(frame.station_id == station) & (frame.period == period)]["net"].iloc[0]) for station in stations]
            axis.bar(x + offset, values, width=width, label=label)
        axis.axhline(0, color="black", linewidth=0.6)
        axis.set_xticks(x, stations, rotation=45, ha="right")
        axis.set_ylabel("Net flow (arrivals − departures)")
        axis.set_title(title)
        axis.legend(fontsize=8)
    fig.suptitle("Training-period weekday commute net flow")
    _finish(fig, path)


def plot_flow(stations: list[str], flow: np.ndarray, path: Path) -> None:
    fig, axis = plt.subplots(figsize=(6.4, 5.4))
    image = axis.imshow(flow, cmap="Blues")
    axis.set_xticks(range(len(stations)), stations, rotation=45, ha="right")
    axis.set_yticks(range(len(stations)), stations)
    axis.set_xlabel("Destination station")
    axis.set_ylabel("Origin station")
    axis.set_title("Training internal trips (count)")
    for i in range(flow.shape[0]):
        for j in range(flow.shape[1]):
            axis.text(j, i, str(int(flow[i, j])), ha="center", va="center", fontsize=7)
    fig.colorbar(image, ax=axis, label="Trips")
    _finish(fig, path)


def plot_learning(log_dir: Path, path: Path) -> None:
    frames = []
    for csv_path in sorted(log_dir.glob("*_seed*.csv")):
        if csv_path.name.endswith("_val.csv"):
            continue
        frames.append(pd.read_csv(csv_path))
    if not frames:
        raise FileNotFoundError(f"No learning logs in {log_dir}")
    logs = pd.concat(frames, ignore_index=True)
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.1))
    for model, color in (("vanilla_dqn", "C0"), ("demand_dqn", "C1")):
        frame = logs[logs["model"] == model]
        grouped = frame.groupby("episode")["train_cost"]
        mean = grouped.mean()
        sd = grouped.std(ddof=1)
        smooth = mean.rolling(25, min_periods=1).mean()
        axes[0].plot(mean.index, mean.values, color=color, alpha=0.25, linewidth=0.8)
        axes[0].fill_between(mean.index, mean - sd, mean + sd, color=color, alpha=0.12)
        axes[0].plot(smooth.index, smooth.values, color=color, label=DISPLAY[model])
        val = frame.copy()
        val["val_mean_daily_cost"] = pd.to_numeric(val["val_mean_daily_cost"], errors="coerce")
        val = val[val["val_mean_daily_cost"].notna()]
        val_group = val.groupby("episode")["val_mean_daily_cost"]
        val_mean = val_group.mean()
        val_sd = val_group.std(ddof=1)
        axes[1].plot(val_mean.index, val_mean.values, marker="o", color=color, label=DISPLAY[model])
        axes[1].fill_between(val_mean.index, val_mean - val_sd, val_mean + val_sd, color=color, alpha=0.2)
    axes[0].set_xlabel("Training episode")
    axes[0].set_ylabel("Undiscounted episode cost")
    axes[0].set_title("Training cost (line: 25-episode mean)")
    axes[0].legend(fontsize=8)
    axes[1].set_xlabel("Training episode")
    axes[1].set_ylabel("Validation mean daily cost")
    axes[1].set_title("Greedy validation checkpoints")
    axes[1].legend(fontsize=8)
    fig.suptitle("Bands: sample SD across seeds of the raw episode or checkpoint cost. Left line: 25-episode mean.")
    _finish(fig, path)


def _bar_with_seed_sd(axis, labels: list[str], values: np.ndarray, sds: np.ndarray, ylabel: str, title: str) -> None:
    x = np.arange(len(labels))
    axis.bar(x, values, color="C0")
    for index, (value, sd) in enumerate(zip(values, sds)):
        if np.isfinite(sd) and sd > 0:
            axis.errorbar(index, value, yerr=sd, fmt="none", ecolor="black", capsize=3)
    axis.set_xticks(x, labels, rotation=25, ha="right")
    axis.set_ylabel(ylabel)
    axis.set_title(title)


def plot_service_cost(summary: pd.DataFrame, path: Path) -> None:
    test = summary[summary["split"] == "test"].set_index("method").loc[list(METHODS)]
    labels = [DISPLAY[method] for method in METHODS]
    fig, axes = plt.subplots(1, 2, figsize=(10.6, 4.3))
    _bar_with_seed_sd(
        axes[0],
        labels,
        test["service_per_100"].to_numpy(),
        test["service_per_100_sd"].to_numpy(),
        "Service problems per 100 requests",
        "Test-month service problems",
    )
    _bar_with_seed_sd(
        axes[1],
        labels,
        test["mean_daily_cost"].to_numpy(),
        test["mean_daily_cost_sd"].to_numpy(),
        "Mean daily cost (unmet + diversions + 0.1 × moves)",
        "Test-month daily cost",
    )
    fig.suptitle(ERROR_NOTE, fontsize=9)
    _finish(fig, path)


def plot_demand_groups(groups: pd.DataFrame, path: Path) -> None:
    order = ["low", "medium", "high"]
    fig, axis = plt.subplots(figsize=(8.4, 4.4))
    width = 0.15
    x = np.arange(len(order))
    for index, method in enumerate(METHODS):
        heights = []
        errors = []
        for group in order:
            row = groups[(groups.demand_group == group) & (groups.method == method)]
            if row.empty or int(row.iloc[0]["n_days"]) == 0:
                heights.append(np.nan)
                errors.append(0.0)
            else:
                heights.append(float(row.iloc[0]["service_per_100"]))
                sd = row.iloc[0]["service_per_100_sd"]
                errors.append(0.0 if pd.isna(sd) else float(sd))
        axis.bar(x + (index - 2) * width, heights, width=width, label=DISPLAY[method])
        axis.errorbar(x + (index - 2) * width, heights, yerr=errors, fmt="none", ecolor="black", capsize=2)
    day_notes = []
    for group in order:
        n_days = int(groups.loc[groups.demand_group == group, "n_days"].max()) if (groups.demand_group == group).any() else 0
        day_notes.append(f"{group}\n(n={n_days} days)")
    axis.set_xticks(x, day_notes)
    axis.set_ylabel("Service problems per 100 requests")
    axis.set_xlabel("Test days grouped by training-request terciles")
    axis.legend(fontsize=8)
    axis.set_title(ERROR_NOTE, fontsize=9)
    _finish(fig, path)


def plot_remaining_budget(budget: pd.DataFrame, path: Path) -> None:
    fig, axis = plt.subplots(figsize=(7.2, 4.2))
    colors = {"forecast_greedy": "C0", "vanilla_dqn": "C1", "demand_dqn": "C2"}
    for method in ("forecast_greedy", "vanilla_dqn", "demand_dqn"):
        frame = budget[budget["method"] == method]
        grouped = frame.groupby("minute")["budget"].mean()
        hours = grouped.index.to_numpy(dtype=float) / 60.0
        color = colors[method]
        axis.plot(hours, grouped.to_numpy(), color=color, label=DISPLAY[method])
        axis.scatter([16], [grouped.loc[16 * 60]], color=color, zorder=3)
    axis.set_xlim(6, 22)
    axis.set_ylim(0, 20)
    axis.set_xticks([6, 10, 14, 16, 18, 22])
    axis.set_xlabel("Local time (hour)")
    axis.set_ylabel("Moves remaining")
    axis.set_title("October weekdays. Dots mark 16:00, before the evening peak.")
    axis.legend(fontsize=8)
    _finish(fig, path)


def plot_capacity(sensitivity: pd.DataFrame, path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.2))
    for method in METHODS:
        frame = sensitivity[sensitivity["method"] == method].sort_values("capacity")
        axes[0].plot(frame["capacity"], frame["service_per_100"], marker="o", label=DISPLAY[method])
        sd = frame["service_per_100_sd"].to_numpy(dtype=float)
        y = frame["service_per_100"].to_numpy(dtype=float)
        yerr = np.where(np.isfinite(sd), sd, 0.0)
        if np.any(yerr > 0):
            axes[0].errorbar(frame["capacity"], y, yerr=yerr, fmt="none", ecolor="black", capsize=3)
        axes[1].plot(frame["capacity"], frame["mean_daily_cost"], marker="o", label=DISPLAY[method])
        sd = frame["mean_daily_cost_sd"].to_numpy(dtype=float)
        y = frame["mean_daily_cost"].to_numpy(dtype=float)
        yerr = np.where(np.isfinite(sd), sd, 0.0)
        if np.any(yerr > 0):
            axes[1].errorbar(frame["capacity"], y, yerr=yerr, fmt="none", ecolor="black", capsize=3)
    axes[0].set_xlabel("Docks per station")
    axes[0].set_ylabel("Service problems per 100 requests")
    axes[0].set_title("Transfer test: service")
    axes[1].set_xlabel("Docks per station")
    axes[1].set_ylabel("Mean daily cost")
    axes[1].set_title("Transfer test: cost")
    axes[0].legend(fontsize=7)
    fig.suptitle("Fixed weights, half-full start, same move budget. " + ERROR_NOTE, fontsize=8)
    _finish(fig, path)

"""Station choice, training-only demand tables, and per-day event lists."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, datetime, timedelta

import numpy as np
import pandas as pd

from bike_rebalancing.config import Config
from bike_rebalancing.constants import CLOSE_NS, N_STEPS, OPEN_NS, STEP_NS
from bike_rebalancing.episodes import DayEvents, empty_day
from bike_rebalancing.geo import distance_matrix


@dataclass
class Study:
    stations: list[str]
    station_names: dict[str, str]
    rank_table: pd.DataFrame
    coords: np.ndarray
    coord_source: dict[str, str]
    dist_km: np.ndarray
    forecast_dep: np.ndarray
    forecast_arr: np.ndarray
    n_weekday: int
    n_weekend: int
    days: dict[str, list[DayEvents]]
    flow_matrix: np.ndarray
    hourly: pd.DataFrame
    commute: pd.DataFrame
    replacement_notes: list[dict]
    meta: dict = field(default_factory=dict)


def _calendar(start: date, end: date) -> list[date]:
    days = []
    cursor = start
    while cursor <= end:
        days.append(cursor)
        cursor += timedelta(days=1)
    return days


def _as_date(value) -> date | None:
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return None
    parsed = pd.Timestamp(value)
    if pd.isna(parsed):
        return None
    return parsed.date()


def _is_weekday(day: date) -> bool:
    return day.weekday() < 5


def _split_for(day: date, cfg: Config) -> str:
    if cfg.train_start <= day <= cfg.train_end:
        return "train"
    if cfg.val_start <= day <= cfg.val_end:
        return "val"
    if cfg.test_start <= day <= cfg.test_end:
        return "test"
    return "outside"


def activity_table(train_eligible: pd.DataFrame) -> pd.DataFrame:
    departures = train_eligible.groupby("start_station_id", observed=True).size()
    arrivals = train_eligible.groupby("end_station_id", observed=True).size()
    station_ids = sorted(set(departures.index) | set(arrivals.index))
    rows = []
    for station_id in station_ids:
        dep = int(departures.get(station_id, 0))
        arr = int(arrivals.get(station_id, 0))
        rows.append({"station_id": station_id, "departures": dep, "arrivals": arr, "activity": dep + arr})
    table = pd.DataFrame(rows)
    if table.empty:
        return table
    table = table.sort_values(["activity", "station_id"], ascending=[False, True], kind="mergesort")
    table["rank"] = np.arange(1, len(table) + 1)
    return table.reset_index(drop=True)


def choose_stations(ranked_ids: list[str], undirected_edges: set[tuple[str, str]], k: int) -> tuple[list[str], list[dict]]:
    """Drop isolated stations and replace them from the remaining rank list.

    A station is isolated when it has no trip whose other end is also selected.
    The graph does not need to be a single connected component.
    """
    if len(ranked_ids) < k:
        raise ValueError(f"Need at least {k} candidate stations, found {len(ranked_ids)}.")
    selected = list(ranked_ids[:k])
    rest = list(ranked_ids[k:])
    notes: list[dict] = []
    rank_index = {station_id: index for index, station_id in enumerate(ranked_ids)}
    for _ in range(len(ranked_ids) + 1):
        chosen = set(selected)
        degree = {station_id: 0 for station_id in selected}
        for left, right in undirected_edges:
            if left in chosen and right in chosen and left != right:
                degree[left] += 1
                degree[right] += 1
        isolated = [station_id for station_id in selected if degree[station_id] == 0]
        if not isolated:
            return selected, notes
        if not rest:
            raise RuntimeError("Isolated stations remain and no replacement candidate is left.")
        victim = max(isolated, key=lambda station_id: rank_index[station_id])
        nxt = rest.pop(0)
        notes.append(
            {
                "removed": victim,
                "inserted": nxt,
                "reason": "no internal trip with another selected station",
            }
        )
        selected[selected.index(victim)] = nxt
    raise RuntimeError("Station replacement did not terminate.")


def _names_for(frame: pd.DataFrame, station_ids: list[str]) -> dict[str, str]:
    names = {}
    for station_id in station_ids:
        started = frame.loc[frame["start_station_id"] == station_id, "start_station_name"].dropna()
        ended = frame.loc[frame["end_station_id"] == station_id, "end_station_name"].dropna()
        pool = started if len(started) else ended
        if len(pool) == 0:
            names[station_id] = ""
        else:
            names[station_id] = str(pool.mode().iloc[0])
    return names


def _coordinates(train_eligible: pd.DataFrame, station_ids: list[str]) -> tuple[np.ndarray, dict[str, str]]:
    coords = np.zeros((len(station_ids), 2), dtype=np.float64)
    source = {}
    spread = {}
    for index, station_id in enumerate(station_ids):
        start_rows = train_eligible[train_eligible["start_station_id"] == station_id]
        lat = start_rows["start_lat"].to_numpy(dtype=np.float64)
        lon = start_rows["start_lng"].to_numpy(dtype=np.float64)
        finite = np.isfinite(lat) & np.isfinite(lon)
        if finite.any():
            coords[index, 0] = float(np.median(lat[finite]))
            coords[index, 1] = float(np.median(lon[finite]))
            source[station_id] = "training_start_median"
            spread[station_id] = {
                "n": int(finite.sum()),
                "lat_std": float(np.std(lat[finite])),
                "lng_std": float(np.std(lon[finite])),
            }
            continue
        end_rows = train_eligible[train_eligible["end_station_id"] == station_id]
        lat = end_rows["end_lat"].to_numpy(dtype=np.float64)
        lon = end_rows["end_lng"].to_numpy(dtype=np.float64)
        finite = np.isfinite(lat) & np.isfinite(lon)
        if not finite.any():
            raise ValueError(f"Station {station_id} has no training coordinates.")
        coords[index, 0] = float(np.median(lat[finite]))
        coords[index, 1] = float(np.median(lon[finite]))
        source[station_id] = "training_end_median_fallback"
        spread[station_id] = {
            "n": int(finite.sum()),
            "lat_std": float(np.std(lat[finite])),
            "lng_std": float(np.std(lon[finite])),
        }
    return coords, source, spread


def _forecast(
    internal: pd.DataFrame,
    calendar_days: list[date],
    station_index: dict[str, int],
) -> tuple[np.ndarray, np.ndarray, int, int]:
    n_stations = len(station_index)
    dep = np.zeros((2, n_stations, N_STEPS), dtype=np.float64)
    arr = np.zeros((2, n_stations, N_STEPS), dtype=np.float64)
    n_weekday = sum(1 for day in calendar_days if _is_weekday(day))
    n_weekend = len(calendar_days) - n_weekday
    if n_weekday == 0 or n_weekend == 0:
        raise ValueError("Training calendar is missing weekdays or weekends.")
    if len(internal):
        start_ns = internal["start_ns"].to_numpy(dtype=np.int64)
        origin = internal["start_station_id"].map(station_index).to_numpy(dtype=np.int64)
        start_type = np.array([0 if _is_weekday(day) else 1 for day in internal["start_date"]], dtype=np.int64)
        start_slot = (start_ns - OPEN_NS) // STEP_NS
        for row_type, station, slot in zip(start_type, origin, start_slot):
            if 0 <= slot < N_STEPS:
                dep[int(row_type), int(station), int(slot)] += 1.0
        end_ns = internal["return_ns"].to_numpy(dtype=np.int64)
        dest = internal["end_station_id"].map(station_index).to_numpy(dtype=np.int64)
        end_dates = pd.to_datetime(internal["ended_at"]).dt.date
        end_type = np.array([0 if _is_weekday(day) else 1 for day in end_dates], dtype=np.int64)
        end_slot = (end_ns - OPEN_NS) // STEP_NS
        inside = (end_ns >= OPEN_NS) & (end_ns < CLOSE_NS)
        for row_type, station, slot, keep in zip(end_type, dest, end_slot, inside):
            if keep and 0 <= slot < N_STEPS:
                arr[int(row_type), int(station), int(slot)] += 1.0
    dep[0] /= n_weekday
    dep[1] /= n_weekend
    arr[0] /= n_weekday
    arr[1] /= n_weekend
    return dep, arr, n_weekday, n_weekend


def _build_days(
    internal: pd.DataFrame,
    calendar_days: list[date],
    station_index: dict[str, int],
) -> list[DayEvents]:
    grouped: dict[date, list[tuple]] = {day: [] for day in calendar_days}
    if len(internal):
        for row in internal.itertuples(index=False):
            grouped[row.start_date].append(
                (
                    int(row.start_ns),
                    int(row.return_ns),
                    int(station_index[row.start_station_id]),
                    int(station_index[row.end_station_id]),
                    str(row.ride_id),
                )
            )
    days = []
    for day in calendar_days:
        events = grouped.get(day, [])
        events.sort(key=lambda item: (item[0], item[4]))
        if not events:
            days.append(empty_day(day, _is_weekday(day)))
            continue
        days.append(
            DayEvents(
                date=day,
                is_weekday=_is_weekday(day),
                start_ns=np.array([item[0] for item in events], dtype=np.int64),
                return_ns=np.array([item[1] for item in events], dtype=np.int64),
                origin=np.array([item[2] for item in events], dtype=np.int16),
                dest=np.array([item[3] for item in events], dtype=np.int16),
                ride_id=np.array([item[4] for item in events], dtype=object),
            )
        )
    return days


def _hourly(frame: pd.DataFrame, sample: str) -> pd.DataFrame:
    if frame.empty:
        return pd.DataFrame(columns=["sample", "hour", "departures", "arrivals"])
    dep_hour = frame["started_at"].dt.hour
    arr_hour = frame["ended_at"].dt.hour
    rows = []
    for hour in range(24):
        rows.append(
            {
                "sample": sample,
                "hour": hour,
                "departures": int((dep_hour == hour).sum()),
                "arrivals": int((arr_hour == hour).sum()),
            }
        )
    return pd.DataFrame(rows)


def _clock_ns(series: pd.Series) -> np.ndarray:
    midnight = series.dt.normalize().to_numpy().astype("datetime64[ns]").astype(np.int64)
    values = series.to_numpy().astype("datetime64[ns]").astype(np.int64)
    return values - midnight


def _commute(frame: pd.DataFrame, sample: str, station_ids: list[str]) -> pd.DataFrame:
    rows = []
    if frame.empty:
        return pd.DataFrame(columns=["sample", "period", "station_id", "departures", "arrivals", "net"])
    start_week = np.array([_is_weekday(day) for day in frame["start_date"]], dtype=bool)
    end_week = np.array([_is_weekday(day) for day in pd.to_datetime(frame["ended_at"]).dt.date], dtype=bool)
    start_clock = _clock_ns(frame["started_at"])
    end_clock = _clock_ns(frame["ended_at"])
    windows = {"am_0700_1000": (7 * 3600 * 1_000_000_000, 10 * 3600 * 1_000_000_000), "pm_1600_1900": (16 * 3600 * 1_000_000_000, 19 * 3600 * 1_000_000_000)}
    for period, (left, right) in windows.items():
        dep_keep = start_week & (start_clock >= left) & (start_clock < right)
        arr_keep = end_week & (end_clock >= left) & (end_clock < right)
        dep_counts = frame.loc[dep_keep].groupby("start_station_id").size()
        arr_counts = frame.loc[arr_keep].groupby("end_station_id").size()
        for station_id in station_ids:
            departures = int(dep_counts.get(station_id, 0))
            arrivals = int(arr_counts.get(station_id, 0))
            rows.append(
                {
                    "sample": sample,
                    "period": period,
                    "station_id": station_id,
                    "departures": departures,
                    "arrivals": arrivals,
                    "net": arrivals - departures,
                }
            )
    return pd.DataFrame(rows)


def _name_conflicts(frame: pd.DataFrame) -> dict:
    start = frame.dropna(subset=["start_station_id", "start_station_name"])
    id_to_names = start.groupby("start_station_id")["start_station_name"].nunique()
    name_to_ids = start.groupby("start_station_name")["start_station_id"].nunique()
    return {
        "station_ids_with_multiple_start_names": int((id_to_names > 1).sum()),
        "start_names_with_multiple_ids": int((name_to_ids > 1).sum()),
    }


def build_study(corpus: pd.DataFrame, cfg: Config) -> Study:
    eligible = corpus.loc[corpus["eligible"]].copy()
    eligible["start_date"] = [_as_date(day) for day in eligible["start_date"]]
    eligible["split"] = [
        _split_for(day, cfg) if isinstance(day, date) else "outside" for day in eligible["start_date"]
    ]
    train = eligible[eligible["split"] == "train"].copy()
    if train.empty:
        raise ValueError("Training window has no eligible Jersey City trips.")
    ranked = activity_table(train)
    edges: set[tuple[str, str]] = set()
    pair_frame = train.loc[train["start_station_id"].ne(train["end_station_id"]), ["start_station_id", "end_station_id"]]
    for origin, dest in pair_frame.itertuples(index=False):
        if origin > dest:
            origin, dest = dest, origin
        edges.add((str(origin), str(dest)))
    selected_rank_order, notes = choose_stations(ranked["station_id"].tolist(), edges, cfg.n_stations)
    stations = sorted(selected_rank_order)
    station_index = {station_id: index for index, station_id in enumerate(stations)}
    chosen = set(stations)
    internal = eligible[
        eligible["start_station_id"].isin(chosen) & eligible["end_station_id"].isin(chosen)
    ].copy()
    train_internal = internal[internal["split"] == "train"]
    names = _names_for(train, stations)
    coords, coord_source, coord_spread = _coordinates(train, stations)
    dist = distance_matrix(coords[:, 0], coords[:, 1], radius_km=cfg.earth_radius_km)
    train_calendar = _calendar(cfg.train_start, cfg.train_end)
    forecast_dep, forecast_arr, n_weekday, n_weekend = _forecast(train_internal, train_calendar, station_index)
    days = {
        "train": _build_days(train_internal, train_calendar, station_index),
        "val": _build_days(
            internal[internal["split"] == "val"],
            _calendar(cfg.val_start, cfg.val_end),
            station_index,
        ),
        "test": _build_days(
            internal[internal["split"] == "test"],
            _calendar(cfg.test_start, cfg.test_end),
            station_index,
        ),
    }
    flow = np.zeros((len(stations), len(stations)), dtype=np.int64)
    for origin, dest in zip(train_internal["start_station_id"], train_internal["end_station_id"]):
        flow[station_index[origin], station_index[dest]] += 1
    directed = int(np.sum(flow > 0))
    hourly = pd.concat(
        [
            _hourly(train, "city_eligible_train"),
            _hourly(train_internal, "internal_train"),
        ],
        ignore_index=True,
    )
    commute = pd.concat(
        [
            _commute(train, "city_eligible_train", stations),
            _commute(train_internal, "internal_train", stations),
        ],
        ignore_index=True,
    )
    rank_selected = ranked[ranked["station_id"].isin(chosen)].copy()
    rank_selected["selected"] = True
    retention = {}
    for split in ("train", "val", "test"):
        city_n = int((eligible["split"] == split).sum())
        internal_n = int((internal["split"] == split).sum())
        retention[split] = {
            "calendar_days": len(days[split]),
            "city_eligible": city_n,
            "internal": internal_n,
            "retention": (internal_n / city_n) if city_n else None,
            "days_with_internal_requests": int(sum(day.n_requests > 0 for day in days[split])),
        }
    bike_types = train["rideable_type"].value_counts(dropna=False).to_dict()
    meta = {
        "stations_canonical_order": stations,
        "stations_rank_order": selected_rank_order,
        "directed_pairs_train": directed,
        "possible_directed_pairs": len(stations) * (len(stations) - 1),
        "retention": retention,
        "bike_types_train_city_eligible": {str(key): int(value) for key, value in bike_types.items()},
        "name_conflicts_train_city": _name_conflicts(train),
        "replacement_count": len(notes),
        "earth_radius_km": cfg.earth_radius_km,
        "coordinate_spread": coord_spread,
    }
    return Study(
        stations=stations,
        station_names=names,
        rank_table=ranked,
        coords=coords,
        coord_source=coord_source,
        dist_km=dist,
        forecast_dep=forecast_dep,
        forecast_arr=forecast_arr,
        n_weekday=n_weekday,
        n_weekend=n_weekend,
        days=days,
        flow_matrix=flow,
        hourly=hourly,
        commute=commute,
        replacement_notes=notes,
        meta=meta,
    )

"""Read Citi Bike zip archives and apply the study filters."""

from __future__ import annotations

import hashlib
import re
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from bike_rebalancing.constants import (
    CLOSE_NS,
    MAX_DURATION_NS,
    MIN_DURATION_NS,
    OPEN_NS,
    ZIP_NAMES,
)

COLUMNS = (
    "ride_id",
    "rideable_type",
    "started_at",
    "ended_at",
    "start_station_name",
    "start_station_id",
    "end_station_name",
    "end_station_id",
    "start_lat",
    "start_lng",
    "end_lat",
    "end_lng",
    "member_casual",
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _is_metadata(name: str) -> bool:
    base = name.replace("\\", "/").split("/")[-1]
    return (
        name.startswith("__MACOSX/")
        or "/__MACOSX/" in name
        or base.startswith("._")
        or base.startswith(".")
        or not base.lower().endswith(".csv")
    )


def _blank_to_na(series: pd.Series) -> pd.Series:
    out = series.astype("string").str.strip()
    return out.mask(out.str.lower().isin(["", "nan", "none", "<na>", "null"]))


def read_zip_frame(path: Path) -> tuple[pd.DataFrame, dict]:
    """Read every real CSV member. Returns the frame and per-file audit facts."""
    crc_bad = None
    with zipfile.ZipFile(path) as archive:
        crc_bad = archive.testzip()
        members = [name for name in archive.namelist() if not _is_metadata(name)]
        frames = []
        for name in members:
            with archive.open(name) as handle:
                frames.append(pd.read_csv(handle, dtype=str, low_memory=False))
    if not frames:
        raise ValueError(f"{path.name} contains no CSV member.")
    frame = pd.concat(frames, ignore_index=True)
    frame.columns = [str(col).strip().lstrip("\ufeff") for col in frame.columns]
    info = {
        "filename": path.name,
        "size_bytes": path.stat().st_size,
        "sha256": sha256_file(path),
        "crc_ok": crc_bad is None,
        "crc_bad_member": crc_bad or "",
        "n_csv_members": len(members),
        "csv_members": "|".join(members),
        "n_rows": int(len(frame)),
        "n_cols": int(frame.shape[1]),
        "columns": "|".join(frame.columns),
    }
    return frame, info


def _file_month(filename: str) -> str:
    match = re.search(r"JC-(\d{6})", filename)
    if not match:
        raise ValueError(f"Cannot read month from {filename}.")
    return match.group(1)


def load_raw_tables(raw_dir: Path) -> tuple[pd.DataFrame, list[dict]]:
    """Load the six archives in calendar order and attach file-level fields."""
    frames = []
    infos = []
    for name in ZIP_NAMES:
        path = raw_dir / name
        if not path.exists():
            raise FileNotFoundError(path)
        frame, info = read_zip_frame(path)
        info["file_month"] = _file_month(name)
        for col in ("ride_id", "rideable_type", "start_station_name", "start_station_id", "end_station_name", "end_station_id", "member_casual"):
            if col in frame.columns:
                frame[col] = _blank_to_na(frame[col])
        frame["started_at_raw"] = frame["started_at"]
        frame["ended_at_raw"] = frame["ended_at"]
        frame["started_at"] = pd.to_datetime(frame["started_at"], format="mixed", errors="coerce")
        frame["ended_at"] = pd.to_datetime(frame["ended_at"], format="mixed", errors="coerce")
        frame["source_file"] = name
        frame["file_month"] = info["file_month"]
        frame["source_row"] = np.arange(len(frame), dtype=np.int64)
        start_id = frame["start_station_id"]
        end_id = frame["end_station_id"]
        info["n_jc_both"] = int((start_id.str.startswith("JC") & end_id.str.startswith("JC")).sum())
        info["n_null_ride_id"] = int(frame["ride_id"].isna().sum())
        info["n_null_started"] = int(frame["started_at"].isna().sum())
        info["n_null_ended"] = int(frame["ended_at"].isna().sum())
        info["n_null_start_station"] = int(start_id.isna().sum())
        info["n_null_end_station"] = int(end_id.isna().sum())
        both_times = frame["started_at"].notna() & frame["ended_at"].notna()
        dur_ns = np.full(len(frame), np.iinfo(np.int64).min, dtype=np.int64)
        if both_times.any():
            dur_ns[both_times.to_numpy()] = (
                frame.loc[both_times, "ended_at"].astype("int64").to_numpy()
                - frame.loc[both_times, "started_at"].astype("int64").to_numpy()
            )
        info["n_negative_duration"] = int((both_times.to_numpy() & (dur_ns < 0)).sum())
        info["n_dup_ride_id_within_file"] = int(frame["ride_id"].dropna().duplicated().sum())
        valid_start = frame["started_at"].notna()
        info["started_min"] = str(frame.loc[valid_start, "started_at"].min()) if valid_start.any() else ""
        info["started_max"] = str(frame.loc[valid_start, "started_at"].max()) if valid_start.any() else ""
        start_month = frame["started_at"].dt.strftime("%Y%m")
        end_month = frame["ended_at"].dt.strftime("%Y%m")
        info["n_start_outside_file_month"] = int((valid_start & (start_month != info["file_month"])).sum())
        info["n_end_outside_file_month"] = int((frame["ended_at"].notna() & (end_month != info["file_month"])).sum())
        info["n_trip_spans_month"] = int(
            (frame["started_at"].notna() & frame["ended_at"].notna() & (start_month != end_month)).sum()
        )
        nulls = {}
        for col in frame.columns:
            if col in {"source_row"}:
                continue
            nulls[col] = int(frame[col].isna().sum())
        info["nulls"] = nulls
        frames.append(frame)
        infos.append(info)
    corpus = pd.concat(frames, ignore_index=True)
    return corpus, infos


def prepare_corpus(raw_dir: Path, min_duration_sec: int, max_duration_sec: int) -> tuple[pd.DataFrame, list[dict], dict]:
    """Clean the corpus and flag eligible Jersey City trips.

    Deduplication keeps the first ride_id in file-month then row order.
    Eligibility is evaluated after that cleaning step.
    """
    raw, infos = load_raw_tables(raw_dir)
    raw_rows = int(len(raw))
    ride_ok = raw["ride_id"].notna()
    duplicated_id = ride_ok & raw["ride_id"].duplicated(keep=False)
    n_dup_ids = int(raw.loc[duplicated_id, "ride_id"].nunique())
    n_dup_rows = int(duplicated_id.sum())
    ordered = raw.sort_values(["file_month", "source_row"], kind="mergesort")
    deduped = ordered.drop_duplicates("ride_id", keep="first")
    null_id_rows = ordered[ordered["ride_id"].isna()]
    cleaned = pd.concat([deduped[deduped["ride_id"].notna()], null_id_rows], ignore_index=True)

    started = cleaned["started_at"]
    ended = cleaned["ended_at"]
    both_np = (started.notna() & ended.notna()).to_numpy()
    dur_ns = np.zeros(len(cleaned), dtype=np.int64)
    if both_np.any():
        dur_ns[both_np] = (
            ended.to_numpy()[both_np].astype("datetime64[ns]").astype(np.int64)
            - started.to_numpy()[both_np].astype("datetime64[ns]").astype(np.int64)
        )
    start_id = cleaned["start_station_id"]
    end_id = cleaned["end_station_id"]
    valid_np = (
        both_np
        & start_id.notna().to_numpy()
        & end_id.notna().to_numpy()
        & cleaned["ride_id"].notna().to_numpy()
        & (dur_ns >= 0)
    )
    jc_both = (
        start_id.fillna("").str.startswith("JC").to_numpy()
        & end_id.fillna("").str.startswith("JC").to_numpy()
    )
    different = start_id.fillna("").to_numpy() != end_id.fillna("").to_numpy()
    min_ns = int(min_duration_sec) * 1_000_000_000
    max_ns = int(max_duration_sec) * 1_000_000_000
    duration_ok = (dur_ns >= min_ns) & (dur_ns <= max_ns)
    start_ns = np.full(len(cleaned), -1, dtype=np.int64)
    if both_np.any():
        midnight = started.dt.normalize().to_numpy().astype("datetime64[ns]").astype(np.int64)
        started_ns = started.to_numpy().astype("datetime64[ns]").astype(np.int64)
        start_ns[both_np] = started_ns[both_np] - midnight[both_np]
    service_ok = (start_ns >= OPEN_NS) & (start_ns < CLOSE_NS)
    eligible = valid_np & jc_both & different & duration_ok & service_ok

    cleaned = cleaned.copy()
    cleaned["duration_ns"] = dur_ns
    cleaned["start_ns"] = start_ns
    cleaned["return_ns"] = np.where(both_np, start_ns + dur_ns, -1)
    cleaned["start_date"] = started.dt.date
    cleaned["valid"] = valid_np
    cleaned["jc_both"] = jc_both
    cleaned["eligible"] = eligible
    cleaned["start_lat"] = pd.to_numeric(cleaned["start_lat"], errors="coerce")
    cleaned["start_lng"] = pd.to_numeric(cleaned["start_lng"], errors="coerce")
    cleaned["end_lat"] = pd.to_numeric(cleaned["end_lat"], errors="coerce")
    cleaned["end_lng"] = pd.to_numeric(cleaned["end_lng"], errors="coerce")

    funnel = {
        "raw_rows": raw_rows,
        "duplicate_ride_ids": n_dup_ids,
        "duplicate_ride_rows": n_dup_rows,
        "rows_after_dedup": int(len(cleaned)),
        "valid_rows": int(valid_np.sum()),
        "jc_both_on_raw_sum_of_files": int(sum(info["n_jc_both"] for info in infos)),
        "jc_both_after_dedup": int(jc_both.sum()),
        "eligible_rows": int(eligible.sum()),
        "negative_duration": int(sum(info["n_negative_duration"] for info in infos)),
        "min_duration_ns": min_ns,
        "max_duration_ns": max_ns,
        "reference_duration_bounds_match": min_ns == MIN_DURATION_NS and max_ns == MAX_DURATION_NS,
    }
    return cleaned, infos, funnel

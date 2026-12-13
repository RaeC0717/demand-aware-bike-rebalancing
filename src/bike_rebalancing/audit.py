"""Write the data manifest and the audit note from recomputed counts."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from bike_rebalancing.constants import (
    REFERENCE_BYTES,
    REFERENCE_MAY_COLS,
    REFERENCE_MAY_JC,
    REFERENCE_MAY_ROWS,
    REFERENCE_SHA256,
    REFERENCE_TOTAL_JC,
    REFERENCE_TOTAL_ROWS,
)


def _fmt(value: int) -> str:
    return f"{value:,}"


def write_manifest(infos: list[dict], path: Path) -> None:
    rows = []
    for info in infos:
        rows.append({key: value for key, value in info.items() if key != "nulls"})
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(path, index=False)


def acceptance_notes(infos: list[dict]) -> list[str]:
    notes = []
    by_name = {info["filename"]: info for info in infos}
    may = by_name["JC-202505-citibike-tripdata.csv.zip"]
    checks = [
        ("May rows", may["n_rows"], REFERENCE_MAY_ROWS),
        ("May columns", may["n_cols"], REFERENCE_MAY_COLS),
        ("May JC-JC station ids", may["n_jc_both"], REFERENCE_MAY_JC),
        ("All raw rows", sum(info["n_rows"] for info in infos), REFERENCE_TOTAL_ROWS),
        ("All JC-JC station ids", sum(info["n_jc_both"] for info in infos), REFERENCE_TOTAL_JC),
    ]
    for name, got, expected in checks:
        status = "PASS" if got == expected else "FAIL"
        notes.append(f"- {name}: computed {got:,}, reference {expected:,}, {status}")
    for info in infos:
        name = info["filename"]
        hash_ok = info["sha256"] == REFERENCE_SHA256[name]
        size_ok = info["size_bytes"] == REFERENCE_BYTES[name]
        notes.append(
            f"- {name}: sha256 {'PASS' if hash_ok else 'FAIL'}, "
            f"bytes {'PASS' if size_ok else 'FAIL'}, CRC {'PASS' if info['crc_ok'] else 'FAIL'}"
        )
    return notes


def may_acceptance_ok(infos: list[dict]) -> bool:
    may = next(info for info in infos if info["filename"].startswith("JC-202505"))
    return (
        may["n_rows"] == REFERENCE_MAY_ROWS
        and may["n_cols"] == REFERENCE_MAY_COLS
        and may["n_jc_both"] == REFERENCE_MAY_JC
        and may["crc_ok"]
        and may["sha256"] == REFERENCE_SHA256[may["filename"]]
    )


def write_audit_markdown(
    infos: list[dict],
    funnel: dict,
    path: Path,
    extra_sections: list[str] | None = None,
) -> None:
    lines = [
        "# Jersey City trip-data audit",
        "",
        "This file is recomputed from the official zip archives in `data/raw/`.",
        "Timestamps are the New York wall times stored in the files, with or without milliseconds. Station ids are strings.",
        "Zip members named `__MACOSX` or `._` are skipped.",
        "",
        "Source: [System data](https://citibikenyc.com/system-data) · "
        "[Download index](https://s3.amazonaws.com/tripdata/index.html) · "
        "[Data-sharing policy](https://citibikenyc.com/data-sharing-policy) · "
        "[GBFS](https://gbfs.citibikenyc.com/gbfs/2.3/gbfs.json)",
        "",
        "The live GBFS feed is not used as a 2025 dock capacity or bike count.",
        "",
        "## Acceptance checks",
        "",
        "Reference values come from an earlier local check. The program counts first, then compares.",
        "",
        *acceptance_notes(infos),
        "",
        "## Raw files",
        "",
        "| File | Raw rows | Columns | Both ends JC | Zip bytes | CRC |",
        "|---|---:|---:|---:|---:|---|",
    ]
    for info in infos:
        lines.append(
            f"| {info['filename']} | {_fmt(info['n_rows'])} | {info['n_cols']} | "
            f"{_fmt(info['n_jc_both'])} | {_fmt(info['size_bytes'])} | "
            f"{'pass' if info['crc_ok'] else 'fail'} |"
        )
    lines += [
        "",
        "## Columns, nulls, duplicates, and month boundaries",
        "",
        f"The six files contain {_fmt(funnel['raw_rows'])} raw rows.",
        f"Duplicate `ride_id` values: {_fmt(funnel['duplicate_ride_ids'])}, covering {_fmt(funnel['duplicate_ride_rows'])} rows.",
        f"Rows after deduplication: {_fmt(funnel['rows_after_dedup'])}. Negative durations, summed across files before deduplication: {_fmt(funnel['negative_duration'])}.",
        "",
        "| File | Start-time range | Start outside file month | End outside file month | Trip spans a month | Duplicate ride_id in file | Negative duration | Null start time | Null station id |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for info in infos:
        lines.append(
            f"| {info['file_month']} | {info['started_min']} → {info['started_max']} | "
            f"{_fmt(info['n_start_outside_file_month'])} | {_fmt(info['n_end_outside_file_month'])} | "
            f"{_fmt(info['n_trip_spans_month'])} | {_fmt(info['n_dup_ride_id_within_file'])} | "
            f"{_fmt(info['n_negative_duration'])} | {_fmt(info['n_null_started'])} | "
            f"{_fmt(info['n_null_start_station'] + info['n_null_end_station'])} |"
        )
    lines += [
        "",
        "The May check is applied before the duration and clock filters: raw row count, column count, and rows whose station ids both start with `JC`.",
        "Rows that cross a month boundary are kept and assigned by the calendar date of `started_at`. Rows outside the three windows are excluded.",
        "",
        "## Filter funnel",
        "",
        "A row is invalid when the ride id, a timestamp, or a station id is missing, or when the duration is negative. Deduplication keeps the earlier file month and source row.",
        "",
        f"- Raw rows: {_fmt(funnel['raw_rows'])}",
        f"- After deduplication: {_fmt(funnel['rows_after_dedup'])}",
        f"- After dropping invalid rows: {_fmt(funnel['valid_rows'])}",
        f"- Both station ids start with JC, after deduplication: {_fmt(funnel['jc_both_after_dedup'])}",
        f"- Different stations, duration 1 to 60 minutes, start in [06:00, 22:00): {_fmt(funnel['eligible_rows'])}",
        "",
        "Bike type is pooled in the later sample. That ignores dock and battery differences between electric and classic bikes.",
        "",
    ]
    if extra_sections:
        lines.extend(extra_sections)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")

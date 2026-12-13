"""Fixed service-day grid used by the simulator and the demand tables."""

from __future__ import annotations

OPEN_MINUTE = 6 * 60
CLOSE_MINUTE = 22 * 60
STEP_MINUTES = 30
N_STEPS = (CLOSE_MINUTE - OPEN_MINUTE) // STEP_MINUTES  # 32

NS = 1_000_000_000
OPEN_NS = OPEN_MINUTE * 60 * NS
CLOSE_NS = CLOSE_MINUTE * 60 * NS
STEP_NS = STEP_MINUTES * 60 * NS
HOUR_NS = 3600 * NS

# Weekday peak windows, half-open, attributed by request start time.
AM_PEAK = (7 * HOUR_NS, 10 * HOUR_NS)
PM_PEAK = (16 * HOUR_NS, 19 * HOUR_NS)

MIN_DURATION_NS = 60 * NS
MAX_DURATION_NS = 3600 * NS

# Published file names. October has no ".csv" segment in the zip name.
ZIP_NAMES = (
    "JC-202505-citibike-tripdata.csv.zip",
    "JC-202506-citibike-tripdata.csv.zip",
    "JC-202507-citibike-tripdata.csv.zip",
    "JC-202508-citibike-tripdata.csv.zip",
    "JC-202509-citibike-tripdata.csv.zip",
    "JC-202510-citibike-tripdata.zip",
)

REFERENCE_SHA256 = {
    "JC-202505-citibike-tripdata.csv.zip": "86ac38dbd61e35dcee351f8280836d8164257238d97f18ec14ed9915b5ed2de7",
    "JC-202506-citibike-tripdata.csv.zip": "a4f4fd5c3c92bffde1c950427582f635654dd29926dd53c458aa55598b1e8226",
    "JC-202507-citibike-tripdata.csv.zip": "84f69ef475f460d7e7f76d35f46287d8cdffba85c5c81dcdfb3fd327ee52822d",
    "JC-202508-citibike-tripdata.csv.zip": "908ebdebd8aec67dcf86d8afb13462070406569b1eb18ae623c596e163d21e7c",
    "JC-202509-citibike-tripdata.csv.zip": "df0838152df101009227cc3f7eca312c9f10a67c9b39e33edbba279d9a1f2bbb",
    "JC-202510-citibike-tripdata.zip": "117bee222d29447f350b5a2237e2cc0c1de26d13d39822901b2d0870906fe8a8",
}
REFERENCE_BYTES = {
    "JC-202505-citibike-tripdata.csv.zip": 3096305,
    "JC-202506-citibike-tripdata.csv.zip": 3493084,
    "JC-202507-citibike-tripdata.csv.zip": 3883467,
    "JC-202508-citibike-tripdata.csv.zip": 3654182,
    "JC-202509-citibike-tripdata.csv.zip": 4251679,
    "JC-202510-citibike-tripdata.zip": 3599746,
}
REFERENCE_MAY_ROWS = 93227
REFERENCE_MAY_COLS = 13
REFERENCE_MAY_JC = 43358
REFERENCE_TOTAL_ROWS = 626794
REFERENCE_TOTAL_JC = 299691

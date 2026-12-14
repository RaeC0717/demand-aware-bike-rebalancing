# Demand-Aware Bike Rebalancing

Does a demand feature help a DQN rebalance Citi Bike stations in Jersey City? The feature is the training-window mean of departures and arrivals over the next two half hours. Vanilla DQN and demand-aware DQN share the network, the reward, the sampled training days, the update schedule, the validation rule, and seeds 0–4. Both are compared with greedy policies under the same daily move budget.

On the October 2025 test set, the feature does not help. Forecast greedy has the lowest service-problem rate and the lowest daily cost. Demand-aware DQN is worse than vanilla DQN. Paired date-bootstrap intervals for both gaps lie entirely above zero.

These numbers describe this simulator. Completed trips are replayed as requests. A real operation would also have travel time, overnight inventory, and riders who never started a trip.

## October 2025 test

Eight stations, assumed capacity 20, 10 bikes at 06:00, and a budget of 20 bike-moves. A service problem is an empty station at rental time or a full dock at the destination, counted per 100 requests. Daily cost is `unmet + diversions + 0.1 * bikes moved`. DQN cells are the mean across five seeds, with the sample standard deviation.

| Policy | Service / 100 | Daily cost | Budget used |
| --- | ---: | ---: | ---: |
| No rebalance | 10.70 | 13.29 | 0.00 |
| Inventory greedy | 6.46 | 10.03 | 1.00 |
| Forecast greedy | 3.48 | 5.29 | 0.48 |
| Vanilla DQN | 5.36 ± 0.88 | 8.52 ± 1.13 | 0.93 |
| Demand-aware DQN | 6.66 ± 0.59 | 10.19 ± 0.78 | 0.96 |

Demand-aware minus vanilla is +1.303 service problems per 100 requests, 95% interval [0.626, 2.006]. Demand-aware minus forecast greedy is +3.183, 95% interval [2.020, 4.453]. Each interval is a percentile of 2,000 resamples of the 31 October dates, with seeds averaged inside a resample.

Dropping one October date at a time leaves those gaps in 1.14–1.46 and 2.85–3.37. A circular block bootstrap draws five seven-day blocks with replacement, wraps at month-end, keeps the first 31 dates, and repeats that 10,000 times with seed 0. Both comparisons share each date sample. The 95% intervals are [0.76, 1.96] and [1.96, 4.47]. Omitting 4 October leaves demand-aware DQN at 6.54 service problems per 100 requests and inventory greedy at 6.63.

![October service rate and daily cost](results/figures/service_and_move_cost.png)

Weekday mornings, 07:00–10:00, are the exception. Demand-aware DQN has 1.42 service problems per 100 requests, vanilla DQN has 2.60, and forecast greedy has 7.25. Weekday evenings, 16:00–19:00, reverse that order: 7.51, 4.48, and 2.16. On the four highest-demand test days (training tercile cuts at 131 and 156 requests), inventory greedy is 3.64 and forecast greedy is 5.54. At an assumed capacity of 30, with the same frozen weights and a half-full start, vanilla DQN's service rate is 1.26 and forecast greedy's is 1.45; forecast greedy still has the lower daily cost (2.15 versus 3.23).

Before the 16:00 decision on October weekdays, demand-aware DQN has 1.01 moves left on average, vanilla DQN 3.06, and forecast greedy 11.91.

![Remaining transfer budget on October weekdays](results/figures/remaining_budget.png)

## Data

Place the six official Jersey City monthly archives in `data/raw/`. The archives and the processed cache are not in git.

- `JC-202505-citibike-tripdata.csv.zip`
- `JC-202506-citibike-tripdata.csv.zip`
- `JC-202507-citibike-tripdata.csv.zip`
- `JC-202508-citibike-tripdata.csv.zip`
- `JC-202509-citibike-tripdata.csv.zip`
- `JC-202510-citibike-tripdata.zip`

Source: [Citi Bike system data](https://citibikenyc.com/system-data), directory [https://s3.amazonaws.com/tripdata/index.html](https://s3.amazonaws.com/tripdata/index.html), terms [https://citibikenyc.com/data-sharing-policy](https://citibikenyc.com/data-sharing-policy). The live [GBFS feed](https://gbfs.citibikenyc.com/gbfs/2.3/gbfs.json) is not used as a historical dock count.

Trips are split by the local date of `started_at`: May–August train (17,466 internal requests), September validation (4,469), October test (3,852). Stations, coordinates, and half-hour demand means are fit on the training window only. The eight stations, by training departures plus arrivals, are Grove St PATH (JC115), Hamilton Park (JC009), Bergen Ave & Sip Ave (JC109), Exchange Pl (JC116), Marin Light Rail (JC013), Newport PATH (JC066), Columbus Drive (JC014), and Liberty Light Rail (JC052).

## Setup

```bash
python3.12 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

Pins include NumPy 2.5.5, pandas 3.1.2, PyYAML 6.0.4, matplotlib 3.11.2, pytest 9.2.0, and PyTorch 2.15.0 (CPU). The reported run used Python 3.12.11.

## Run

From the repository root:

```bash
.venv/bin/python run_experiment.py --stage all
```

`make all` calls the same entry point. The run audits the local zip files, rebuilds the study cache, runs the tests, checks a 20-episode smoke training twice, trains both DQN variants for seeds 0–4, evaluates them, and writes figures. A finished stage is reused: training resumes from `results/resume/`, and the study cache is reused while the zip hashes are unchanged.

```bash
.venv/bin/python run_experiment.py --stage audit
.venv/bin/python run_experiment.py --stage baseline
.venv/bin/python -m pytest
.venv/bin/python run_experiment.py --stage smoke
.venv/bin/python run_experiment.py --stage train
.venv/bin/python run_experiment.py --stage eval
.venv/bin/python run_experiment.py --stage plots
```

Published tables, figures, and the ten frozen checkpoints in `results/models/` are already in the repository. `--stage eval` loads those checkpoints. It still needs the zip files to rebuild the request lists. Resume states and smoke-run weights stay local.

## Layout

```text
.
├── Makefile
├── configs/default.yaml
├── data/data_manifest.csv
├── docs/jersey-city-bike-rebalancing.pdf
├── run_experiment.py
├── src/bike_rebalancing/     simulator, policies, training, evaluation, figures
├── tests/
└── results/
    ├── models/               ten frozen checkpoints
    ├── figures/              includes remaining_budget.png
    ├── logs/                 per-seed learning curves and chosen checkpoints
    ├── day_indices/          training-day draws for seeds 0–4
    ├── summary.csv
    ├── daily_results.csv     403 October policy–seed–date rows, among the other splits
    ├── bootstrap_ci.csv
    ├── bootstrap_block.csv
    ├── leave_one_date.csv
    ├── remaining_budget.csv
    ├── demand_groups.csv
    └── capacity_sensitivity.csv
```

`data/data_manifest.csv` records the zip hashes used for the run. `docs/jersey-city-bike-rebalancing.pdf` is the writeup.

## Method

Each day from 06:00 to 22:00 is one episode with 32 decisions. A legal action moves `min(2, origin inventory, free destination docks, remaining budget)` bikes at once, or it holds. The reward is `-(unmet + full-dock diversions + 0.1 * bikes moved)`, with gamma = 1 and no terminal bootstrap. Demand features are training-set mean departures and arrivals over the next two half hours. Days with zero trips stay in that mean.

Checkpoints minimize mean daily validation cost. Ties keep the earlier checkpoint. Test evaluation does not explore and does not update. The capacity-30 row is a transfer test of those frozen weights, with initial inventory reset to half the assumed capacity.

Morning inventory is reset, overnight trips are outside the window, and moves do not take travel time. Capacity and fleet size are scenario assumptions, not counts from the trip file.

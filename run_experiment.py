#!/usr/bin/env python3
"""Run one stage of the rebalancing study."""

from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from bike_rebalancing.pipeline import main

if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Run the whole pipeline: AQS, HMS smoke join, the shared tables and alignment checks,
Task 1, the demo map, Task 2 and, with a PurpleAir key, the sensors.

    python run_pipeline.py                     # data and output go in this folder
    python run_pipeline.py --data-root PATH    # or somewhere else
    python run_pipeline.py --force             # redo steps whose output exists

A step is skipped when all of its outputs already exist. The PurpleAir steps run
only if PURPLEAIR_API_KEY is set or an earlier pull is cached in the data root.
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent
PROCESSED = "data/processed"
TASK2_SMOKE = f"{PROCESSED}/task2_smoke"
TASK2_WINDOW = "all=2022-01-01:2025-12-31"


def has_purpleair(root: Path, env=os.environ) -> bool:
    """A key to pull with, or an earlier pull to reuse."""
    return bool(env.get("PURPLEAIR_API_KEY")) or (
        root / "data" / "raw" / "purpleair" / "pa_candidate_sensors.csv").exists()


def steps(hms_windows, purpleair=False):
    """(name, command, outputs). Commands run from the data root."""
    def smoke_join(stations, out_dir, windows=hms_windows):
        command = [str(REPO / "hms_smoke" / "hms_smoke.py"), "join",
                   "--stations", stations, "--data-dir", "data", "--out-dir", out_dir]
        for window in windows:
            command += ["--window", window]
        return command

    core = [
        ("aqs", [str(REPO / "aqs_pipeline.py")],
         [f"{PROCESSED}/{n}.parquet" for n in ("stations", "aqs_hourly", "aqs_daily")]),
        ("smoke", smoke_join(f"{PROCESSED}/stations.parquet", PROCESSED),
         [f"{PROCESSED}/smoke_exposure.parquet", f"{PROCESSED}/smoke_exposure_hourly.parquet"]),
    ]
    sensor_smoke = f"{PROCESSED}/purpleair_smoke"
    sensors = [
        ("purpleair", [str(REPO / "purpleair_pipeline.py")],
         [f"{PROCESSED}/purpleair_{n}.parquet" for n in ("stations", "daily")]),
        ("purpleair_smoke",
         smoke_join(f"{PROCESSED}/purpleair_stations.parquet", sensor_smoke),
         [f"{sensor_smoke}/smoke_exposure.parquet"]),
    ] if purpleair else []
    # The shared tables come before the analyses, which read only those.
    shared = [
        ("integrate", [str(REPO / "integrate.py"), "--processed", PROCESSED],
         [f"{PROCESSED}/integrated_hourly.parquet", f"{PROCESSED}/integrated_daily.parquet"]),
        ("validate", [str(REPO / "validate_alignment.py"), "--processed", PROCESSED,
                      "--out", "output/validation"],
         ["output/validation/alignment_report.md"]),
    ]
    tasks = [
        ("task1", ["-m", "task1.run", "--processed", PROCESSED, "--out", "output/task1"],
         ["output/task1/summary_daily.csv"]),
        ("map", ["-m", "task1.demo_map", "--processed", PROCESSED, "--hms-data", "data",
                 "--out", "output/task1/demo_map.html"],
         ["output/task1/demo_map.html"]),
    ]
    if purpleair:
        # Kept apart from output/task1 because it holds PurpleAir data.
        tasks.append(("sensors", ["-m", "task1.sensors", "--processed", PROCESSED,
                                  "--hms-data", "data", "--out", "output/purpleair"],
                      ["output/purpleair/coverage.csv",
                       "output/purpleair/demo_map_with_purpleair.html"]))
    # Task 2 trains on every day, so it gets its own all-days smoke join; the
    # shared one above covers only the Task 1 windows.
    task2 = [
        ("task2_smoke", smoke_join(f"{PROCESSED}/stations.parquet", TASK2_SMOKE,
                                   [TASK2_WINDOW]),
         [f"{TASK2_SMOKE}/smoke_exposure.parquet"]),
        ("task2", ["-m", "task2.run", "--processed", PROCESSED, "--smoke", TASK2_SMOKE,
                   "--out", "output/task2"],
         ["output/task2/metrics.csv"]),
    ]
    return core + sensors + shared + tasks + task2


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data-root", default=str(REPO),
                        help="folder that holds data/ and output/")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--hms-window", action="append", default=[],
                        help="passed to hms_smoke.py --window; replaces its default windows")
    args = parser.parse_args(argv)
    root = Path(args.data_root).resolve()
    root.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "PYTHONIOENCODING": "utf-8",
           "PYTHONPATH": os.pathsep.join(filter(None, [str(REPO), os.environ.get("PYTHONPATH")]))}

    rebuilt = False
    purpleair = has_purpleair(root, env)
    if not purpleair:
        print("== purpleair: no PURPLEAIR_API_KEY or cached pull, leaving sensors out",
              flush=True)
    for name, command, outputs in steps(args.hms_window, purpleair):
        # Anything downstream of a rebuilt step is stale.
        if not (args.force or rebuilt) and all((root / o).exists() for o in outputs):
            print(f"== {name}: outputs exist, skipping", flush=True)
            continue
        print(f"== {name}", flush=True)
        code = subprocess.run([sys.executable, *command], cwd=root, env=env).returncode
        if code:
            if name == "validate":
                # The report is written even when a check fails, and leaving it
                # there would make the next run skip the check.
                for output in outputs:
                    (root / output).unlink(missing_ok=True)
            print(f"step '{name}' failed with exit code {code}", file=sys.stderr)
            return code
        rebuilt = True
    print(f"done: outputs are in {root / 'output'} (task1, task2, validation)")
    return 0


if __name__ == "__main__":
    sys.exit(main())

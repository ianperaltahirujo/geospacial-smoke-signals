#!/usr/bin/env python3
"""Run the whole pipeline: AQS, HMS smoke join, Task 1 and the demo map.

    python run_pipeline.py                     # data and output go in this folder
    python run_pipeline.py --data-root PATH    # or somewhere else
    python run_pipeline.py --force             # redo steps whose output exists

A step is skipped when all of its outputs already exist.
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent
PROCESSED = "data/processed"


def steps(hms_windows):
    """(name, command, outputs). Commands run from the data root."""
    join = [str(REPO / "hms_smoke" / "hms_smoke.py"), "join",
            "--stations", f"{PROCESSED}/stations.parquet",
            "--data-dir", "data", "--out-dir", PROCESSED]
    for window in hms_windows:
        join += ["--window", window]
    return [
        ("aqs", [str(REPO / "aqs_pipeline.py")],
         [f"{PROCESSED}/{n}.parquet" for n in ("stations", "aqs_hourly", "aqs_daily")]),
        ("smoke", join,
         [f"{PROCESSED}/smoke_exposure.parquet", f"{PROCESSED}/smoke_exposure_hourly.parquet"]),
        ("task1", ["-m", "task1.run", "--processed", PROCESSED, "--out", "output/task1"],
         ["output/task1/summary_daily.csv"]),
        ("map", ["-m", "task1.demo_map", "--processed", PROCESSED, "--hms-data", "data",
                 "--out", "output/task1/demo_map.html"],
         ["output/task1/demo_map.html"]),
    ]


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
    for name, command, outputs in steps(args.hms_window):
        # Anything downstream of a rebuilt step is stale.
        if not (args.force or rebuilt) and all((root / o).exists() for o in outputs):
            print(f"== {name}: outputs exist, skipping", flush=True)
            continue
        print(f"== {name}", flush=True)
        code = subprocess.run([sys.executable, *command], cwd=root, env=env).returncode
        if code:
            print(f"step '{name}' failed with exit code {code}", file=sys.stderr)
            return code
        rebuilt = True
    print(f"done: outputs are in {root / 'output' / 'task1'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""Run Task 1 and save its tables and figures.

    python -m task1.run --processed data/processed --out output/task1
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from . import data, figures, query


def check_coverage(daily: pd.DataFrame) -> None:
    for period in query.PERIODS:
        part = query.in_period(daily, period)
        if part.empty or part["smoke_main"].notna().sum() == 0:
            raise SystemExit(f"no monitor-days with a smoke status for {period}; "
                             "check the HMS date windows and the AQS years")


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--processed", default="data/processed")
    parser.add_argument("--out", default="output/task1")
    args = parser.parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    daily = data.load_daily(args.processed)
    check_coverage(daily)
    hourly = data.load_hourly(args.processed)

    tables = {
        "summary_daily": query.summarize(daily),
        "summary_hourly": query.summarize(hourly, unit="monitor-hour", by="hour_utc"),
        "by_density": query.by_density(daily),
        "integration_value": query.integration_value(daily),
    }
    for name, table in tables.items():
        table.to_csv(out / f"{name}.csv", index=False)
        print(f"\n== {name}")
        print(table.T.to_string(header=False) if name.startswith("summary")
              else table.to_string(index=False))
    for path in figures.make_all(daily, out):
        print(f"saved {path}")


if __name__ == "__main__":
    main()

"""What the corrected PurpleAir sensors add to the monitors.

    python -m task1.sensors --processed data/processed --hms-data data \
        --out output/purpleair

Role 3 picks sensors from a box around Pennsylvania, so the ones outside the
state are dropped here using the Census state outline, which is downloaded into
<hms-data>/boundaries/ the first time.

Everything written here comes from PurpleAir data, so it stays out of the repo
and the final ZIP. Data from PurpleAir: https://www.purpleair.com
"""
from __future__ import annotations

import argparse
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import pyproj
import shapely

from . import data, demo_map, query

# No selected sensor sits within the 50 m collocation distance of a monitor, so a
# sensor counts as a new location only beyond the wider 1 km radius Role 3 uses.
NEAR_M = 1000.0


def _metres(points: pd.DataFrame, crs="EPSG:5070"):
    to_m = pyproj.Transformer.from_crs("EPSG:4326", crs, always_xy=True)
    return to_m.transform(points["lon"].to_numpy(), points["lat"].to_numpy())


def in_state(points: pd.DataFrame, states: gpd.GeoDataFrame, code: str = "PA") -> np.ndarray:
    """True for each row of `points` that falls inside the state's outline."""
    outline = states.loc[states["STUSPS"] == code, "geometry"]
    if outline.empty:
        raise ValueError(f"no state with code {code!r} in the boundary file")
    return shapely.intersects_xy(shapely.union_all(outline.values),
                                 *_metres(points, states.crs))


def distance_to_nearest_m(points: pd.DataFrame, others: pd.DataFrame) -> np.ndarray:
    """Distance from each row of `points` to the closest row of `others`."""
    px, py = _metres(points)
    ox, oy = _metres(others)
    return np.hypot(px[:, None] - ox[None, :], py[:, None] - oy[None, :]).min(axis=1,
                                                                             initial=np.inf)


def coverage(monitors: pd.DataFrame, sensors: pd.DataFrame,
             near_m: float = NEAR_M) -> pd.DataFrame:
    """Per event: how many places and days the sensors add beyond the monitors."""
    rows = []
    for period in query.EVENTS:
        monitor_days = query.in_period(monitors, period)
        sensor_days = query.in_period(sensors, period).dropna(subset=["pm25_ugm3"])
        sites = monitor_days.drop_duplicates(["lat", "lon"])
        places = sensor_days.drop_duplicates("station_id")
        far = places.loc[distance_to_nearest_m(places, sites) > near_m, "station_id"]
        new = sensor_days[sensor_days["station_id"].isin(far)]
        split = query.compare(sensor_days, "smoke_main")
        rows.append({
            "period": period,
            "monitor_locations": len(sites),
            "sensors_reporting": len(places),
            "sensors_beyond_1km_of_a_monitor": len(far),
            "monitor_days": len(monitor_days),
            "sensor_days": len(sensor_days),
            "new_location_days": len(new),
            "new_location_days_under_plume": int(new["smoke_main"].astype("boolean").sum()),
            "sensor_days_unknown_smoke": split["n_unknown_smoke"],
            "sensor_median_inside": split["median_inside"],
            "sensor_median_outside": split["median_outside"],
        })
    return pd.DataFrame(rows)


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--processed", default="data/processed")
    parser.add_argument("--hms-data", default="data")
    parser.add_argument("--out", default="output/purpleair")
    args = parser.parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    sensors = data.load_sensor_daily(args.processed)
    inside = in_state(sensors, demo_map.hms_smoke.load_boundary(args.hms_data))
    dropped = sensors.loc[~inside, "station_id"].nunique()
    print(f"left out {dropped} sensors outside Pennsylvania")
    sensors = sensors[inside]
    table = coverage(data.load_daily(args.processed), sensors)
    table.to_csv(out / "coverage.csv", index=False)
    print(table.T.to_string(header=False))
    path = demo_map.build(args.processed, args.hms_data,
                          out / "demo_map_with_purpleair.html", sensors)
    print(f"saved {path} ({path.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()

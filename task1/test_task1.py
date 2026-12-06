from types import SimpleNamespace

import geopandas as gpd
import numpy as np
import pandas as pd
import shapely

import run_pipeline
from task1 import data, demo_map, query
from task1 import sensors as sensors_module


def table(rows):
    df = pd.DataFrame(rows, columns=["station_id", "date", "pm25_ugm3", "smoke_main"])
    df["date"] = pd.to_datetime(df["date"])
    df["smoke_main"] = df["smoke_main"].astype("boolean")
    return df


def test_compare_ignores_unknown_smoke():
    df = table([("a", "2023-06-07", 100, True), ("b", "2023-06-07", 80, True),
                ("c", "2023-06-07", 10, False), ("d", "2023-06-07", 20, False),
                ("e", "2023-06-07", 999, pd.NA)])
    got = query.compare(df, "smoke_main")
    assert (got["n_inside"], got["n_outside"], got["n_unknown_smoke"]) == (2, 2, 1)
    assert got["median_inside"] == 90 and got["median_outside"] == 15
    assert got["median_difference"] == 75
    assert got["cliffs_delta"] == 1


def test_compare_with_an_empty_group():
    got = query.compare(table([("a", "2024-04-01", 5, False)]), "smoke_main")
    assert got["n_inside"] == 0
    assert np.isnan(got["median_difference"]) and np.isnan(got["mannwhitney_p"])


def test_same_time_uses_only_dates_with_both_groups():
    df = table([("a", "2023-06-07", 50, True), ("b", "2023-06-07", 20, False),
                ("a", "2023-06-08", 90, True), ("b", "2023-06-08", 70, True)])
    days = query.same_time(df, "smoke_main")
    assert list(days["difference"]) == [30]


def test_same_time_when_nothing_is_inside():
    assert query.same_time(table([("a", "2024-04-01", 5, False)]), "smoke_main").empty


def test_same_time_by_hour_does_not_mix_hours():
    df = table([("a", "2023-06-07", 50, True), ("b", "2023-06-07", 20, False),
                ("a", "2023-06-07", 90, True)])
    df["hour_utc"] = pd.to_datetime(["2023-06-07 15:00", "2023-06-07 15:00",
                                     "2023-06-07 16:00"], utc=True)
    assert list(query.same_time(df, "smoke_main", "hour_utc")["difference"]) == [30]
    got = query.same_time_summary(df, "smoke_main", "hour_utc")
    assert (got["same_time_pairs"], got["same_time_dates"]) == (1, 1)


def test_flags_keep_unknown_and_unassessed_null():
    status = ["inside_main", "light_only", "outside", "unknown", "not_assessed"]
    out = data.add_flags(pd.DataFrame({"smoke_status": status}))
    assert out["smoke_main"].tolist()[:3] == [True, False, False]
    assert out["smoke_incl_light"].tolist()[:3] == [True, True, False]
    assert out["smoke_main"].isna().tolist() == [False, False, False, True, True]
    assert out["smoke_incl_light"].isna().tolist() == [False, False, False, True, True]


def test_loaders_read_the_integrated_tables_by_source(tmp_path):
    daily = pd.DataFrame({
        "station_id": ["a", "a", "s"], "source": ["AQS", "AQS", "PurpleAir"],
        "date_local": ["2023-06-07", "2022-01-01", "2023-06-07"], "pm25_final": [50.0, 5.0, 40.0],
        "smoke_status": ["inside_main", "not_assessed", "outside"], "density": ["Heavy", None, "None"]})
    hourly = pd.DataFrame({
        "station_id": ["a"], "source": ["AQS"], "date_local": ["2023-06-07"], "pm25_final": [50.0],
        "time_utc": pd.to_datetime(["2023-06-07 15:00"], utc=True), "smoke_status": ["unknown"]})
    daily.to_parquet(tmp_path / "integrated_daily.parquet")
    hourly.to_parquet(tmp_path / "integrated_hourly.parquet")
    out = data.load_daily(tmp_path).sort_values("date")
    assert out["pm25_ugm3"].tolist() == [5.0, 50.0] and out["smoke_main"].isna().tolist() == [True, False]
    assert data.load_sensor_daily(tmp_path)["pm25_ugm3"].tolist() == [40.0]
    assert data.load_hourly(tmp_path)["smoke_main"].isna().tolist() == [True]


def test_coverage_counts_only_sensors_away_from_monitors():
    monitors = table([("m", "2023-06-07", 40, True)]).assign(lat=40.0, lon=-77.0)
    sensors = table([("near", "2023-06-07", 30, True), ("far", "2023-06-07", 50, True),
                     ("far", "2023-06-08", 10, pd.NA)])
    sensors["lat"] = [40.001, 41.0, 41.0]
    sensors["lon"] = -77.0
    june = sensors_module.coverage(monitors, sensors).set_index("period").loc["June 2023"]
    assert (june["sensors_reporting"], june["sensors_beyond_1km_of_a_monitor"]) == (2, 1)
    assert (june["new_location_days"], june["new_location_days_under_plume"]) == (2, 1)
    assert june["sensor_days_unknown_smoke"] == 1


def test_coverage_with_no_sensors_in_a_period():
    monitors = table([("m", "2025-08-07", 5, False)]).assign(lat=40.0, lon=-77.0)
    empty = table([]).assign(lat=[], lon=[])
    august = sensors_module.coverage(monitors, empty).set_index("period").loc["August 2025"]
    assert august["sensors_reporting"] == 0 and august["new_location_days"] == 0


def test_in_state_drops_sensors_across_the_border():
    states = gpd.GeoDataFrame({"STUSPS": ["PA"]}, geometry=[shapely.box(-80, 40, -75, 42)],
                              crs="EPSG:4326").to_crs("EPSG:5070")
    points = pd.DataFrame({"lat": [41.0, 41.0], "lon": [-77.0, -74.0]})
    assert sensors_module.in_state(points, states).tolist() == [True, False]


def test_state_outlines_keep_only_states_on_the_map():
    states = gpd.GeoDataFrame(
        {"STUSPS": ["PA", "CA"]},
        geometry=[shapely.box(-80, 40, -75, 42), shapely.box(-124, 33, -115, 42)],
        crs="EPSG:4326")
    assert [f["properties"]["state"] for f in demo_map.state_outlines(states)] == ["PA"]


def test_pipeline_leaves_purpleair_out_without_a_key_or_cache(tmp_path):
    assert not run_pipeline.has_purpleair(tmp_path, env={})
    assert run_pipeline.has_purpleair(tmp_path, env={"PURPLEAIR_API_KEY": "x"})
    names = [name for name, _, _ in run_pipeline.steps([])]
    assert not any("purpleair" in n or n == "sensors" for n in names)
    with_pa = [n for n, _, _ in run_pipeline.steps([], True)]
    assert with_pa == ["aqs", "smoke", "purpleair", "purpleair_smoke", "integrate", "validate",
                       "task1", "map", "sensors", "task2_smoke", "task2"]


def test_pipeline_stops_on_a_failed_check_and_runs_it_again(tmp_path, monkeypatch):
    names = [n for n, _, _ in run_pipeline.steps([])]
    assert names == ["aqs", "smoke", "integrate", "validate", "task1", "map",
                     "task2_smoke", "task2"]
    for name, _, outputs in run_pipeline.steps([]):
        if names.index(name) < names.index("validate"):
            for output in outputs:
                (tmp_path / output).parent.mkdir(parents=True, exist_ok=True)
                (tmp_path / output).touch()
    report = tmp_path / "output" / "validation" / "alignment_report.md"
    ran = []

    def failing_check(command, cwd, env):
        ran.append(command)
        report.parent.mkdir(parents=True, exist_ok=True)
        report.write_text("FAIL", encoding="utf-8")
        return SimpleNamespace(returncode=1)

    monkeypatch.delenv("PURPLEAIR_API_KEY", raising=False)
    monkeypatch.setattr(run_pipeline.subprocess, "run", failing_check)
    assert run_pipeline.main(["--data-root", str(tmp_path)]) == 1
    assert len(ran) == 1 and not report.exists()

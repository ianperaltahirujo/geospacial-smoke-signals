import numpy as np
import pandas as pd
import pytest

from task1 import data, query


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


def test_join_daily_keeps_unmatched_days_unknown():
    aqs = pd.DataFrame({"station_id": ["a", "a"],
                        "date_local": [pd.Timestamp("2023-06-07").date(),
                                       pd.Timestamp("2022-01-01").date()],
                        "pm25_ugm3": [50.0, 5.0]})
    smoke = pd.DataFrame({"station_id": ["a"], "date": [pd.Timestamp("2023-06-07")],
                          "density": ["Heavy"], "smoke_main": pd.array([True], "boolean"),
                          "smoke_incl_light": pd.array([True], "boolean"),
                          "data_status": ["ok"]})
    out = data.join_daily(aqs, smoke).sort_values("date")
    assert list(out["data_status"]) == ["outside_hms_windows", "ok"]
    assert out["smoke_main"].isna().tolist() == [True, False]


def test_join_daily_rejects_duplicate_smoke_rows():
    aqs = pd.DataFrame({"station_id": ["a"], "date_local": [pd.Timestamp("2023-06-07").date()],
                        "pm25_ugm3": [50.0]})
    smoke = pd.DataFrame({"station_id": ["a", "a"], "date": [pd.Timestamp("2023-06-07")] * 2,
                          "density": ["Heavy"] * 2, "smoke_main": [True] * 2,
                          "smoke_incl_light": [True] * 2, "data_status": ["ok"] * 2})
    with pytest.raises(pd.errors.MergeError):
        data.join_daily(aqs, smoke)

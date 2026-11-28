"""Tests for the classification rules (pandas only)."""
import pandas as pd

import hms_core as core

DAY = pd.Timestamp("2023-06-28")
NEXT = pd.Timestamp("2023-06-29")


def make_polys(rows, day=DAY):
    raw = pd.DataFrame(rows, columns=["Satellite", "Start", "End", "Density"])
    return core.clean_attributes(raw, day)


def stations(n):
    return pd.DataFrame({"station_key": range(n), "source": "aqs",
                         "station_id": [str(i) for i in range(n)]})


def pairs(*items):
    return pd.DataFrame(items, columns=["station_key", "poly_id"])


def test_times():
    got = core.parse_hms_time(pd.Series(
        ["2023179 1100", "2023179 900", "2023366 1200", "2024366 1200", "junk", None]))
    assert got[0] == pd.Timestamp("2023-06-28 11:00", tz="UTC")
    assert got[1] == pd.Timestamp("2023-06-28 09:00", tz="UTC")
    assert pd.isna(got[2])
    assert got[3] == pd.Timestamp("2024-12-31 12:00", tz="UTC")
    assert got[4:].isna().all()


def test_density():
    got = core.normalize_density(pd.Series(["Light", " HEAVY ", "5.000", 16, 27, "", None]))
    assert list(got) == ["Light", "Heavy", "Light", "Medium", "Heavy", "Unknown", "Unknown"]


def test_polygon_hours():
    p = make_polys([
        ["G", "2023179 1200", "2023179 1500", "Light"],
        ["G", "2023179 1150", "2023179 1210", "Light"],
        ["G", "2023179 1300", "2023179 1300", "Light"],
        ["G", "2023179 1500", "2023179 1400", "Light"],  # reversed: excluded
    ])
    h = core.polygon_hours(p).groupby("poly_id")["hour_utc"].apply(
        lambda s: list(s.dt.hour))
    assert h["20230628_0000"] == [12, 13, 14]
    assert h["20230628_0001"] == [11, 12]
    assert h["20230628_0002"] == [13]
    assert "20230628_0003" not in h
    assert list(p["time_ok"]) == [True, True, True, False]


def test_daily_highest_density_and_no_data():
    p = make_polys([
        ["G", "2023179 1100", "2023179 1400", "Light"],
        ["G", "2023179 1200", "2023179 1300", "Heavy"],
    ])
    out = core.build_daily(
        stations(3), [DAY, NEXT], {DAY: "ok", NEXT: "missing"},
        pairs((0, "20230628_0000"), (0, "20230628_0001"), (1, "20230628_0000")), p,
    ).set_index(["station_key", "date"])

    a, b, c = (out.loc[(i, DAY)] for i in range(3))
    assert a["density"] == "Heavy" and a["smoke_main"] and a["overlap_flag"]
    assert a["mixed_density"] and a["n_polygons"] == 2
    assert a["hours_with_polygon"] == 3 and a["hours_with_main"] == 1
    assert b["density"] == "Light" and not b["smoke_main"] and b["smoke_incl_light"]
    assert not b["overlap_flag"]
    assert c["density"] == "None" and not c["smoke_main"] and not c["smoke_incl_light"]
    gap = out.loc[(0, NEXT)]
    assert pd.isna(gap["density"]) and pd.isna(gap["smoke_main"])
    assert pd.isna(gap["n_polygons"]) and gap["data_status"] == "missing"


def test_unknown_density_is_not_false():
    p = make_polys([["G", "2023179 1100", "2023179 1400", ""]])
    out = core.build_daily(stations(1), [DAY], {DAY: "ok"},
                           pairs((0, "20230628_0000")), p).iloc[0]
    assert out["density"] == "Unknown"
    assert pd.isna(out["smoke_main"]) and pd.isna(out["smoke_incl_light"])


def test_hourly_night_is_unknown():
    p = make_polys([["G", "2023179 1200", "2023179 1400", "Medium"]])
    out = core.build_hourly(stations(2), [DAY], {DAY: "ok"},
                            pairs((0, "20230628_0000")), p)
    assert len(out) == 48
    out = out.set_index(["station_key", out["hour_utc"].dt.hour])
    assert out.loc[(0, 12), "density"] == "Medium" and out.loc[(0, 13), "smoke_main"]
    assert out.loc[(1, 12), "density"] == "None" and not out.loc[(1, 12), "smoke_main"]
    assert pd.isna(out.loc[(0, 3), "smoke_main"])
    assert out.loc[(0, 3), "data_status"] == "no_polygons_this_hour"


def test_hourly_spill_from_previous_file():
    p = make_polys([["G", "2023179 2300", "2023180 0100", "Heavy"]])
    out = core.build_hourly(stations(2), [NEXT], {DAY: "ok", NEXT: "missing"},
                            pairs((0, "20230628_0000")), p)
    out = out.set_index(["station_key", out["hour_utc"].dt.hour])
    assert out.loc[(0, 0), "density"] == "Heavy"
    assert pd.isna(out.loc[(1, 0), "density"])  # today's file is missing
    assert out.loc[(1, 5), "data_status"] == "file_unavailable"


def test_untimed_polygon():
    p = make_polys([
        ["G", "bad", "bad", "Heavy"],
        ["G", "2023179 1200", "2023179 1300", "Light"],
    ])
    hit = pairs((0, "20230628_0000"))
    daily = core.build_daily(stations(1), [DAY], {DAY: "ok"}, hit, p).iloc[0]
    assert daily["smoke_main"] and daily["untimed_polygon"]
    hourly = core.build_hourly(stations(1), [DAY], {DAY: "ok"}, hit, p)
    assert hourly["smoke_main"].isna().all()


def test_no_matches_and_no_polygons():
    p = make_polys([])
    daily = core.build_daily(stations(2), [DAY], {DAY: "no_polygons"}, core.empty_pairs(), p)
    assert list(daily["density"]) == ["None", "None"]
    hourly = core.build_hourly(stations(2), [DAY], {DAY: "no_polygons"}, core.empty_pairs(), p)
    assert hourly["density"].isna().all()

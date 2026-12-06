#!/usr/bin/env python3
"""
Alignment validation and data quality checks (Role 4).

    python3 validate_alignment.py                      # run from the data root (repo folder)
    python3 validate_alignment.py --processed data/processed --out output/validation

Writes to --out:
    alignment_report.md      match coverage, reconciliation summary, quality checks
    reconciliation_diffs.csv every station-day where our daily mean differs from EPA's
    checked_examples.csv     sample of monitor-days to hand-check against role 2's plots
Exit code 1 if any quality check fails, so the pipeline stops loudly.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from schema import FILES, validate

TOLERANCE = 0.5  # ug/m3; EPA's daily means are rounded to 0.1, ours are unrounded


def _table(df: pd.DataFrame) -> str:
    """Plain-text table in a code block (avoids needing the tabulate package)."""
    return "```\n" + df.to_string(index=False) + "\n```"


def _read(processed: Path, name: str):
    path = processed / name
    return pd.read_parquet(path) if path.exists() else None


# ---------------------------------------------------------------- quality checks
def quality_checks(processed: Path):
    """Schema + row count checks on every known file. Returns (lines, n_failed)."""
    lines, failed = [], 0
    for fname, table in FILES.items():
        df = _read(processed, fname)
        if df is None:
            lines.append(f"- SKIP `{fname}`: not found")
            continue
        errs, _ = validate(df, table, raise_on_error=False)
        if len(df) == 0:
            errs.append("table is empty")
        status = "FAIL" if errs else "ok"
        lines.append(f"- {status} `{fname}` ({table}): {len(df):,} rows")
        for e in errs:
            lines.append(f"    - {e}")
        failed += bool(errs)
    return lines, failed


# ---------------------------------------------------------------- match coverage
def match_coverage(processed: Path):
    lines = []
    stations = _read(processed, "stations.parquet")
    daily = _read(processed, "smoke_exposure.parquet")
    hourly = _read(processed, "smoke_exposure_hourly.parquet")
    aqs_daily = _read(processed, "aqs_daily.parquet")
    if stations is None or daily is None:
        return ["Smoke or station files missing; coverage not computed."]

    ids = set(stations.station_id)
    lines.append(f"- Monitors in `stations`: {len(ids)}")

    # Monitors with a valid plume status: at least one station-day with data_status 'ok'.
    ok = daily[daily.data_status == "ok"]
    n_ok = ok.station_id.nunique()
    lines.append(f"- Monitors with at least one valid smoke status day: {n_ok} of {len(ids)} "
                 f"({n_ok / len(ids):.0%})")
    lines.append(f"- Monitors in `stations` but absent from smoke table: "
                 f"{len(ids - set(daily.station_id))}")

    lines.append("\n**Daily smoke rows by `data_status`:**\n")
    lines.append(_table(daily.groupby(["window", "data_status"]).size().rename("rows").reset_index()))

    if hourly is not None:
        lines.append("\n**Hourly smoke rows by `data_status` (why hours have no smoke flag):**\n")
        t = hourly.groupby(["window", "data_status"]).size().rename("rows").reset_index()
        t["share_of_window"] = t["rows"] / t.groupby("window")["rows"].transform("sum")
        t["share_of_window"] = t["share_of_window"].map("{:.1%}".format)
        lines.append(_table(t))
        unknown = hourly.smoke_main.isna().mean()
        lines.append(f"\n- Hourly rows with smoke status unknown (null `smoke_main`): {unknown:.1%}. "
                     "These hours fall outside every timed HMS polygon, so they are "
                     "'unknown', not 'no smoke', and must be excluded from inside/outside "
                     "comparisons.")

    # How many AQS monitor-days can be matched to a smoke status at all
    if aqs_daily is not None:
        d = aqs_daily.copy()
        d["date_key"] = pd.to_datetime(d["date_local"]).dt.normalize()
        s = daily.copy()
        s["date_key"] = pd.to_datetime(s["date"]).dt.normalize()
        # Only compare inside the date windows role 2 actually processed
        span = s.groupby("window").date_key.agg(["min", "max"])
        in_win = pd.Series(False, index=d.index)
        for _, r in span.iterrows():
            in_win |= d.date_key.between(r["min"], r["max"])
        d = d[in_win]
        merged = d.merge(s[["station_id", "date_key", "data_status"]].drop_duplicates(
            ["station_id", "date_key"]), on=["station_id", "date_key"], how="left", indicator=True)
        n = len(merged)
        matched = (merged["_merge"] == "both").sum()
        lines.append(f"\n- AQS monitor-days inside role 2's date windows: {n:,}; with a smoke "
                     f"row: {matched:,} ({matched / n:.1%}); without: {n - matched:,}")
    return lines


# ---------------------------------------------------------------- reconciliation
def reconcile(processed: Path, out: Path):
    ours = _read(processed, "aqs_daily.parquet")
    ref = _read(processed, "epa_daily_reference.parquet")
    if ours is None or ref is None:
        return ["Role 1 daily or EPA reference file missing; reconciliation skipped."]

    ours = ours.assign(date_key=pd.to_datetime(ours["date_local"]).dt.strftime("%Y-%m-%d"))
    ref = ref.assign(date_key=pd.to_datetime(ref["Date Local"]).dt.strftime("%Y-%m-%d"))
    dup = int(ref.duplicated(["station_id", "date_key"]).sum())
    ref = ref.drop_duplicates(["station_id", "date_key"])

    m = ours.merge(ref[["station_id", "date_key", "Arithmetic Mean", "Observation Percent"]],
                   on=["station_id", "date_key"], how="outer", indicator=True)
    both = m[m["_merge"] == "both"].copy()
    both["diff"] = both["pm25_ugm3"] - both["Arithmetic Mean"]
    both["abs_diff"] = both["diff"].abs()
    trunc = np.floor(both["pm25_ugm3"] * 10 + 1e-9) / 10
    trunc_match = float((np.abs(trunc - both["Arithmetic Mean"]) < 1e-6).mean())
    big = both[both.abs_diff > TOLERANCE].sort_values("abs_diff", ascending=False)
    big[["station_id", "date_key", "pm25_ugm3", "Arithmetic Mean", "diff",
         "hours_present", "Observation Percent"]].to_csv(out / "reconciliation_diffs.csv", index=False)

    only_ours = int((m["_merge"] == "left_only").sum())
    only_ref = int((m["_merge"] == "right_only").sum())
    lines = [
        f"- Our daily rows: {len(ours):,}; EPA reference rows: {len(ref):,} "
        f"({dup} duplicate station-days dropped from the reference)",
        f"- Matched station-days: {len(both):,}",
        f"- In ours only: {only_ours:,}; in EPA's only: {only_ref:,} "
        "(cause not checked here; one candidate is days our 75%-of-hours rule excluded)",
        f"- Mean absolute difference: {both.abs_diff.mean():.3f} ug/m3; "
        f"median: {both.abs_diff.median():.3f}; max: {both.abs_diff.max():.2f}",
        f"- Within {TOLERANCE} ug/m3: {(both.abs_diff <= TOLERANCE).mean():.2%} of matched days",
        f"- Exact match after truncating ours to 0.1 ug/m3 (EPA's rounding convention): "
        f"{trunc_match:.2%} of matched days",
        f"- Correlation: {both[['pm25_ugm3', 'Arithmetic Mean']].corr().iloc[0, 1]:.5f}",
        f"- Days differing by more than {TOLERANCE}: {len(big):,} "
        "(listed in `reconciliation_diffs.csv`)",
    ]
    return lines


# ---------------------------------------------------------------- checked examples
def checked_examples(processed: Path, out: Path, n_per_group: int = 5, seed: int = 320):
    daily = _read(processed, "smoke_exposure.parquet")
    aqs = _read(processed, "aqs_daily.parquet")
    if daily is None or aqs is None:
        return ["Smoke or AQS daily file missing; no sample drawn."]
    s = daily[daily.data_status == "ok"].copy()
    s["date_key"] = pd.to_datetime(s["date"]).dt.strftime("%Y-%m-%d")
    a = aqs.assign(date_key=pd.to_datetime(aqs["date_local"]).dt.strftime("%Y-%m-%d"))
    s = s.merge(a[["station_id", "date_key", "pm25_ugm3", "aqi_category"]],
                on=["station_id", "date_key"], how="left")
    flag = lambda c: s[c].fillna(False).astype(bool) if c in s else pd.Series(False, index=s.index)
    s["group"] = np.select(
        [flag("smoke_main"), flag("near_main_edge"), flag("smoke_incl_light")],
        ["inside medium/heavy", "near edge", "light only"], default="no smoke")
    rng = np.random.default_rng(seed)
    parts = []
    for _, g in s.groupby(["window", "group"]):
        parts.append(g.sample(min(n_per_group, len(g)), random_state=int(rng.integers(1e9))))
    sample = pd.concat(parts)[["window", "group", "station_id", "date_key", "density",
                               "smoke_main", "hours_with_main", "pm25_ugm3", "aqi_category"]]
    sample = sample.rename(columns={"date_key": "date"}).sort_values(["window", "group", "date"])
    sample["manual_check"] = ""   # fill in: agree / disagree
    sample["notes"] = ""
    # Never wipe hand-entered answers: carry them over from an existing file.
    path = out / "checked_examples.csv"
    kept = 0
    if path.exists():
        prev = pd.read_csv(path, dtype=str).fillna("")
        keys = ["window", "station_id", "date"]
        if set(keys + ["manual_check", "notes"]) <= set(prev.columns):
            prev = prev[keys + ["manual_check", "notes"]].drop_duplicates(keys)
            sample = sample.drop(columns=["manual_check", "notes"]).merge(prev, on=keys, how="left")
            sample[["manual_check", "notes"]] = sample[["manual_check", "notes"]].fillna("")
            kept = int((sample["manual_check"] != "").sum())
    sample.to_csv(path, index=False)
    return [f"- Drew {len(sample)} monitor-days ({n_per_group} per window and group, seed {seed}) "
            "into `checked_examples.csv`. Open each in role 2's plot, then fill in "
            "`manual_check` (agree / disagree) and `notes`.",
            f"- Hand-entered answers kept from the existing file: {kept}"]


# ---------------------------------------------------------------- main
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    ap.add_argument("--processed", default="data/processed")
    ap.add_argument("--out", default="output/validation")
    args = ap.parse_args(argv)
    processed, out = Path(args.processed), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    q_lines, n_failed = quality_checks(processed)
    sections = [
        ("Data quality checks (schema, ranges, duplicate keys, row counts)", q_lines),
        ("Match coverage", match_coverage(processed)),
        ("Reconciliation: our daily means vs EPA's daily file", reconcile(processed, out)),
        ("Checked examples", checked_examples(processed, out)),
    ]
    report = ["# Alignment validation report\n"]
    for title, body in sections:
        report += [f"## {title}\n", *[str(x) for x in body], ""]
    (out / "alignment_report.md").write_text("\n".join(report), encoding="utf-8")
    print("\n".join(report))
    print(f"saved {out / 'alignment_report.md'}")
    if n_failed:
        print(f"{n_failed} quality check(s) failed", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
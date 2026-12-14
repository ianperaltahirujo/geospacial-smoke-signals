###
# EPA AQS Monitor Pipeline: Role 1 - Luke Shoemaker
# The Code below downloads, cleans, and standardizes the monitor data for 2022-2025 into the team's schema, finds the daily means and official
# categories from the EPA AQI, and saves the EPA's official daily reference summaries for later validation.
#
# The outputs moved to data/processed/:
#   - stations.parquet                : Active PA monitor data and coordinates (for Role 2 and Role 4)
#   - aqs_hourly.parquet              : Clean hourly PM2.5 in UTC with EPA qualifier flags (for Role 4)
#   - aqs_daily.parquet               : Daily mean PM2.5 (>= 75% hours) + AQI category (for Roles 4, 5, and 6)
#   - epa_daily_reference.parquet     : EPA official 24 hour block average daily summaries (for Role 4)
#   - poc_selection_log.csv           : Log that documents primary and replacement POC selections per site
###

# Load necessary libraries
import math
import os
import urllib.request
import zipfile
import numpy as np
import pandas as pd

# Configuration and Directory Setup
YEARS = [2022, 2023, 2024, 2025]
PA_STATE_CODE = "42"
BASE_URL = "https://aqs.epa.gov/aqsweb/airdata/"
RAW_DIR = "data/raw"
PROCESSED_DIR = "data/processed"

os.makedirs(RAW_DIR, exist_ok=True)
os.makedirs(PROCESSED_DIR, exist_ok=True)


# 1. AQI Category Mapping and Automated Unit Tests
def pm25_to_aqi_category(pm25: float) -> str | None:
    """
    Takes input pm25 level and gives it a category for how severe the level is. Higher numbers are more severe.

    Input is a pm25 level float.

    Output is a string of the category.
    """
    # check if level is NaN or a negative number
    if pd.isna(pm25) or pm25 < 0:
        return None

    # create level which truncates the level to 1 decimal point
    # also the + 1e-9 is to fix any floating point glitches
    level = math.floor(pm25 * 10 + 1e-9) / 10.0

    # make categories based on level thresholds
    if level <= 9.0:
        return "Good"
    elif level <= 35.4:
        return "Moderate"
    elif level <= 55.4:
        return "Unhealthy for Sensitive Groups"
    elif level <= 125.4:
        return "Unhealthy"
    elif level <= 225.4:
        return "Very Unhealthy"
    else:
        return "Hazardous"


def test_aqi_breakpoints():
  """
  Test pm25_to_aqi_category() function on various input values, including NaN and negative values, and edge cases.
  Shows what cases failed and what the correct answer should have been.
  """

  # list of test cases that will test all edge cases
  assert pm25_to_aqi_category(0.0) == "Good", "0.0 should be Good"
  assert pm25_to_aqi_category(9.0) == "Good", "9.0 should be Good"
  assert pm25_to_aqi_category(9.09) == "Good", "9.09 should be Good"
  assert pm25_to_aqi_category(9.1) == "Moderate", "9.1 should be Moderate"
  assert pm25_to_aqi_category(35.49) == "Moderate", "35.49 should be Moderate"
  assert pm25_to_aqi_category(35.5) == "Unhealthy for Sensitive Groups", "35.5 should be Unhealthy for Sensitive Groups"
  assert pm25_to_aqi_category(55.4) == "Unhealthy for Sensitive Groups", "55.4 should be Unhealthy for Sensitive Groups"
  assert pm25_to_aqi_category(55.5) == "Unhealthy", "55.5 should be Unhealthy"
  assert pm25_to_aqi_category(125.4) == "Unhealthy", "125.4 should be Unhealthy"
  assert pm25_to_aqi_category(125.5) == "Very Unhealthy", "125.5 should be Very Unhealthy"
  assert pm25_to_aqi_category(225.4) == "Very Unhealthy", "225.4 should be Very Unhealthy"
  assert pm25_to_aqi_category(225.5) == "Hazardous", "225.5 should be Hazardous"
  assert pm25_to_aqi_category(325.1) == "Hazardous", "325.1 should be Hazardous"
  assert pm25_to_aqi_category(-1.0) == None, "-1.0 should be None"
  assert pm25_to_aqi_category(np.nan) == None, "np.nan should be None"
  print("All AQI unit tests passed!")


# 2. Download Raw EPA Files
def download_file(filename: str) -> str:
  """
  Download a pre-generated EPA AirData zip file into data/raw/.

  Input is filename which is the name of the file to download.

  Output is a local file path to the verified zip archive.
  """
  dest = os.path.join(RAW_DIR, filename)
  if os.path.exists(dest) and zipfile.is_zipfile(dest):
      print(f"Using cached {dest}")
      return dest

  if os.path.exists(dest):
      print(f"Cached file {dest} is corrupted; re-downloading...")
      os.remove(dest)

  print(f"Downloading {filename}...")
  tmp_dest = dest + ".tmp"
  urllib.request.urlretrieve(BASE_URL + filename, tmp_dest)
  if not zipfile.is_zipfile(tmp_dest):
      os.remove(tmp_dest)
      raise RuntimeError(
          f"{filename} did not download as a valid zip (EPA server may be busy—try re-running)."
      )
  os.replace(tmp_dest, dest)
  return dest


# 3. Extract and Filter PA Hourly Data
def load_pa_hourly(years: list[int]) -> pd.DataFrame:
  """
  Load EPA hourly PM2.5 CSVs for the given years and filter to PA rows only. It reads each file in 500,000 row chunks so as to not crash.

  Input is years which is a list of integer years to download and load.

  Output is a combined data frame of raw PA hourly PM2.5 records.
  """
  chunks = []
  for yr in years:
      zip_path = download_file(f"hourly_88101_{yr}.zip")
      yr_rows = 0
      with zipfile.ZipFile(zip_path) as zf:
          csv_name = [n for n in zf.namelist() if n.endswith(".csv")][0]
          with zf.open(csv_name) as f:
              reader = pd.read_csv(
                  f,
                  chunksize=500_000,
                  dtype={
                      "State Code": str,
                      "County Code": str,
                      "Site Num": str,
                      "Parameter Code": str,
                      "POC": str,
                      "Qualifier": str,
                  },
                  low_memory=False,
              )

              # once data is cut into smaller chunk filter out any data not from PA
              for chunk in reader:
                  pa = chunk[chunk["State Code"] == PA_STATE_CODE]

                  # check to see if chunk still has any data in it and if it does then add it to chunks
                  if not pa.empty:
                      chunks.append(pa)
                      yr_rows += len(pa)
      print(f"{yr} loaded {yr_rows} rows to PA hourly data")

  # add all of the chunks data into one data frame so it is easier to work with
  final_df = pd.concat(chunks, ignore_index=True)

  return final_df


# 4. Extract EPA Official Daily Reference Summaries
def load_pa_epa_daily(years: list[int]) -> pd.DataFrame:
    """
    Load EPA's pre-generated 24 hour block average daily PM2.5 files for PA. Filter to only the '24-HR BLK AVG' records and keep both normal days and days with special events.

    Input is years which is a list of integer years to download and load.

    Output is a data frame of EPA official daily PM2.5 records for PA daily.
    """
    dfs = []
    for yr in years:
        zip_path = download_file(f"daily_88101_{yr}.zip")
        with zipfile.ZipFile(zip_path) as zf:
            csv_name = [n for n in zf.namelist() if n.endswith(".csv")][0]
            with zf.open(csv_name) as f:
                df = pd.read_csv(
                    f,
                    dtype={
                        "State Code": str,
                        "County Code": str,
                        "Site Num": str,
                        "Parameter Code": str,
                        "POC": str,
                    },
                    low_memory=False,
                )

                # filter out any data not from PA
                # also create copy of df to prevent warnings and free up RAM
                pa = df[(df["State Code"] == PA_STATE_CODE)
                    & (df["Sample Duration"] == "24-HR BLK AVG")
                    & (df["Event Type"].isna() | df["Event Type"].isin(["None", "Included"]))
                    ].copy()

                # add filtered data to df
                dfs.append(pa)
    # combine all dfs into one df
    daily_ref = pd.concat(dfs, ignore_index=True)

    # zfill helps protect leading zeros for area codes
    # use hypthens to prevent id collision
    daily_ref["site_id"] = (
        daily_ref["State Code"].str.zfill(2)
        + "-" + daily_ref["County Code"].str.zfill(3)
        + "-" + daily_ref["Site Num"].str.zfill(4)
    )

    #separate site_id and station_id
    daily_ref["station_id"] = daily_ref["site_id"] + "-" + daily_ref["POC"]
    return daily_ref


# 5. Multiple POC Resolution
def select_pocs(cleaned_df: pd.DataFrame) -> pd.DataFrame:
  """
  Select one active Parameter Occurrence Code (POC) per site at any time. Some site have multiple PM2.5 intruments that measure simultaneously.
  This function picks only POCs with the most valid hours at their site (tie breaker is the lowest POC).
  It also keeps any secondary POC whose active date does not overlap with the already accepted POC.
  It drops any overlapping secondary POCs and records every decision.

  Input is cleaned_df which is a cleaned PA hourly DataFrame with 'site_id', 'POC', and 'time_utc'.

  Output is the logs DataFrame which lists every hour count, active time span, selected flag, and selection reason.
  """
  # group each poc together by its id, and keep the number of hours so we can compare it later with colliding POCs
  counts = (
      cleaned_df.groupby(["site_id", "POC"], as_index=False)
      .agg(
          n_hours=("time_utc", "count"),
          first_utc=("time_utc", "min"),
          last_utc=("time_utc", "max"),
      )
  )

  # convert poc id number to int
  # order poc counts by their site id, then their number of hours (most hours first), and then the actual poc id
  counts["poc_num"] = counts["POC"].astype(int)
  counts = counts.sort_values(
      ["site_id", "n_hours", "poc_num"], ascending=[True, False, True]
  ).reset_index(drop=True)

  selected_flags = []
  reasons = []
  accepted_intervals = {}
  for i in counts.index:
    site = counts.loc[i, "site_id"]
    first = counts.loc[i, "first_utc"]
    last = counts.loc[i, "last_utc"]

    # always keep first site for row
    if site not in accepted_intervals:
        accepted_intervals[site] = [(first, last)]
        selected_flags.append(True)
        reasons.append("primary (most hours)")

    # for any later rows only keep if the dates don't overlap an accepted range
    else:
        overlaps = False
        for start, end in accepted_intervals[site]:
            if first <= end and last >= start:
                overlaps = True
        if overlaps:
            selected_flags.append(False)
            reasons.append("dropped (overlaps primary)")
        else:
            accepted_intervals[site].append((first, last))
            selected_flags.append(True)
            reasons.append("non-overlapping replacement")
  counts["selected"] = selected_flags
  counts["reason"] = reasons
  return counts


# 6. Main ETL Pipeline
def run_pipeline():
    """
    Executes full pipeline for Role 1
    """
    # test AQI categorization before going through pipeline
    test_aqi_breakpoints()

    download_file("aqs_monitors.zip")
    print("\nLoading PA hourly data (2022–2025)...")
    raw = load_pa_hourly(YEARS)

    # build standardized IDs
    # make sure no leading zeros are dropped and codes are formated correctly
    raw["site_id"] = (
        raw["State Code"].str.zfill(2)
        + "-" + raw["County Code"].str.zfill(3)
        + "-" + raw["Site Num"].str.zfill(4)
    )
    raw["station_id"] = raw["site_id"] + "-" + raw["POC"]

    # drop negative values but missing values stay absent
    negative_count = (raw["Sample Measurement"] < 0).sum()
    missing_count = raw["Sample Measurement"].isna().sum()
    print(f"\nData quality check (2022–2025 raw PA): {missing_count:,} NaN, {negative_count:,} negative measurements")
    cleaned = raw[raw["Sample Measurement"].notna() & (raw["Sample Measurement"] >= 0)].copy()

    # make timestamps UTC hour-start and local PA date
    cleaned["time_utc"] = pd.to_datetime(cleaned["Date GMT"] + " " + cleaned["Time GMT"], format="%Y-%m-%d %H:%M", utc=True)
    cleaned["date_local"] = cleaned["time_utc"].dt.tz_convert("Etc/GMT+5").dt.date

    # remove duplicate timestamps across file boundaries
    before_dedup = len(cleaned)
    cleaned = cleaned.drop_duplicates(subset=["station_id", "time_utc"], keep="last")
    print(f"Dropped {before_dedup - len(cleaned):,} duplicates (station_id, time_utc) ")

    # fix colliding POCs and confirm zero overlapping site hours remain
    poc_log = select_pocs(cleaned)
    replacements = poc_log[poc_log["reason"] == "non-overlapping replacement"]
    if not replacements.empty:
        print("\nRetained non-overlapping replacement POCs:")
        print(replacements[["site_id", "POC", "n_hours", "first_utc", "last_utc"]].to_string(index=False))

    # approved pairs of pocs that will be used
    selected_pocs = poc_log[poc_log["selected"].eq(True)][["site_id", "POC"]]
    cleaned = cleaned.merge(selected_pocs, on=["site_id", "POC"], how="inner")

    # find the site and hour combinations that are overlapping
    site_hour_dups = cleaned.duplicated(subset=["site_id", "time_utc"]).sum()
    assert site_hour_dups == 0, f"Unexpected {site_hour_dups} overlapping site-hour rows!"

    # map cleaned hourly data onto the team's shared schema
    # EPA qualifier flags are kept in qc_flag rather than dropped so wildfire smoke events are preserved
    # createdf with all hourly data needed from aqs
    aqs_hourly = pd.DataFrame({
        "station_id": cleaned["station_id"],
        "site_id": cleaned["site_id"],
        "source": "AQS",
        "lat": cleaned["Latitude"].astype(float),
        "lon": cleaned["Longitude"].astype(float),
        "time_utc": cleaned["time_utc"],
        "date_local": cleaned["date_local"],
        "pm25_ugm3": cleaned["Sample Measurement"].astype(float),
        "pm25_corrected": cleaned["Sample Measurement"].astype(float),
        "qc_flag": cleaned["Qualifier"].fillna(""),
    }).sort_values(["station_id", "time_utc"]).reset_index(drop=True)

    # build monitor stations lookup table
    stations = (
        cleaned.sort_values("time_utc")
        .groupby("station_id", as_index=False)
        .agg(
            site_id=("site_id", "last"),
            source=("State Code", lambda _: "AQS"),
            lat=("Latitude", "last"),
            lon=("Longitude", "last"),
            datum=("Datum", "last"),
            state_name=("State Name", "last"),
            county_name=("County Name", "last"),
            poc=("POC", "last"),
            first_utc=("time_utc", "min"),
            last_utc=("time_utc", "max"),
            n_hours=("time_utc", "count"),
        )
    )

    # make hourly data into one summary row per monitor per day
    daily_agg = (
        aqs_hourly.groupby(["station_id", "site_id", "source", "date_local"], as_index=False)
        .agg(
            lat=("lat", "last"),
            lon=("lon", "last"),
            pm25_ugm3=("pm25_ugm3", "mean"),
            hours_present=("pm25_ugm3", "count"),
            has_fire_flag=("qc_flag", lambda s: s.str.contains("IF|IT|IP|IM|IG", regex=True).any()),
        )
    )

    # filter out days with less than 18 counted hours
    daily_agg["completeness_ok"] = daily_agg["hours_present"] >= 18
    aqs_daily = daily_agg[daily_agg["completeness_ok"]].copy()
    aqs_daily["pm25_corrected"] = aqs_daily["pm25_ugm3"]
    aqs_daily["aqi_category"] = aqs_daily["pm25_ugm3"].apply(pm25_to_aqi_category)
    aqs_daily = aqs_daily.sort_values(["station_id", "date_local"]).reset_index(drop=True)

    # load EPA official daily reference for the exact selected monitors
    print("\nLoading EPA official 24-HR BLK AVG daily files (2022–2025)...")
    epa_daily_ref = load_pa_epa_daily(YEARS)
    epa_daily_ref = epa_daily_ref[epa_daily_ref["station_id"].isin(stations["station_id"])].copy()
    ref_dups = epa_daily_ref.duplicated(subset=["station_id", "Date Local"]).sum()
    print(f"EPA daily reference duplicate (station_id, Date Local) rows: {ref_dups:,}")

    # Export standardized parquet tables and POC log to data/processed/
    stations.to_parquet(os.path.join(PROCESSED_DIR, "stations.parquet"), index=False)
    aqs_hourly.to_parquet(os.path.join(PROCESSED_DIR, "aqs_hourly.parquet"), index=False)
    aqs_daily.to_parquet(os.path.join(PROCESSED_DIR, "aqs_daily.parquet"), index=False)
    epa_daily_ref.to_parquet(os.path.join(PROCESSED_DIR, "epa_daily_reference.parquet"), index=False)
    poc_log.to_csv(os.path.join(PROCESSED_DIR, "poc_selection_log.csv"), index=False)

    print("\n=== UPDATED PIPELINE SUMMARY ===")
    print(f"stations.parquet:            {len(stations):,} monitors ({stations['site_id'].nunique()} unique sites)")
    print(f"aqs_hourly.parquet:          {len(aqs_hourly):,} hourly rows")
    print(f"aqs_daily.parquet:           {len(aqs_daily):,} valid daily rows (dropped {(~daily_agg['completeness_ok']).sum():,} days < 75% hours)")
    print(f"epa_daily_reference.parquet: {len(epa_daily_ref):,} reference rows")


if __name__ == "__main__":
    run_pipeline()

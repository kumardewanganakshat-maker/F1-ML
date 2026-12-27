"""Fetch and preprocess real F1 dry race lap, stint & weather data via OpenF1 API."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

import pandas as pd
import requests

BASE_URL = "https://api.openf1.org/v1"
CACHE_DIR = Path("data/fastf1_cache") / "openf1"
OUTPUT_PATH = Path("data/processed_laps.parquet")

SEASONS = [2024, 2025]
# (Circuit short label, OpenF1 country_name / circuit_short_name matcher, Display EventName)
CIRCUITS = [
    ("Bahrain", "Bahrain", "Bahrain Grand Prix"),
    ("Spain", "Spain", "Spanish Grand Prix"),
    ("Britain", "United Kingdom", "British Grand Prix"),
    ("Italy", "Italy", "Italian Grand Prix"),
]

DRY_COMPOUNDS = ["SOFT", "MEDIUM", "HARD"]
FUEL_PENALTY_PER_LAP = 0.033  # seconds per remaining lap of fuel
QUICKLAP_THRESHOLD = 1.07  # keep laps <= 107% of race median lap time
REQUEST_DELAY_SEC = 0.45
MAX_RETRIES = 4


def fetch_json_cached(
    endpoint: str,
    params: dict[str, Any],
    cache_name: str,
    session_http: requests.Session,
) -> list[dict[str, Any]]:
    """Fetch JSON list from OpenF1 API with local disk caching and 429 retry."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_path = CACHE_DIR / f"{cache_name}.json"

    if cache_path.exists():
        with cache_path.open("r", encoding="utf-8") as f:
            return json.load(f)

    url = f"{BASE_URL}/{endpoint.lstrip('/')}"
    last_error: Exception | None = None

    for attempt in range(1, MAX_RETRIES + 1):
        try:
            time.sleep(REQUEST_DELAY_SEC)
            resp = session_http.get(url, params=params, timeout=45)
            if resp.status_code == 429:
                wait = 2.0 * attempt
                print(f"    Rate-limited (429) on /{endpoint}; retrying in {wait:.1f}s...")
                time.sleep(wait)
                continue
            resp.raise_for_status()
            data = resp.json()
            if not isinstance(data, list):
                raise ValueError(f"Unexpected response type for /{endpoint}: {type(data)}")
            with cache_path.open("w", encoding="utf-8") as f:
                json.dump(data, f)
            return data
        except Exception as exc:
            last_error = exc
            if attempt < MAX_RETRIES:
                wait = 1.5 * attempt
                time.sleep(wait)

    raise RuntimeError(f"Failed to fetch {url} with params={params}: {last_error}")


def find_race_session(
    sessions_for_year: list[dict[str, Any]],
    year: int,
    circuit_key: str,
    country_match: str,
) -> dict[str, Any]:
    """Locate the target Race session dict from OpenF1 /sessions response."""
    matches = [
        s
        for s in sessions_for_year
        if s.get("session_type") == "Race"
        and s.get("session_name") == "Race"
        and str(s.get("country_name", "")).strip().lower() == country_match.lower()
    ]
    if circuit_key == "Italy" and len(matches) > 1:
        # Italy hosts both Emilia Romagna (Imola) and Italian GP (Monza)
        monza_matches = [
            s
            for s in matches
            if "monza" in str(s.get("circuit_short_name", "")).lower()
            or "monza" in str(s.get("location", "")).lower()
        ]
        if monza_matches:
            matches = monza_matches

    if not matches:
        raise ValueError(f"No OpenF1 Race session found for {year} {circuit_key} ({country_match}).")
    return matches[0]


def map_stints_to_laps(laps_df: pd.DataFrame, stints_df: pd.DataFrame) -> pd.DataFrame:
    """Attach Stint, Compound, TyreLife, FreshTyre, and is_in_lap flag from /stints."""
    stints = stints_df.copy()
    stints["stint_number"] = pd.to_numeric(stints["stint_number"], errors="coerce")
    stints["lap_start"] = pd.to_numeric(stints["lap_start"], errors="coerce")
    stints["lap_end"] = pd.to_numeric(stints["lap_end"], errors="coerce")
    stints["tyre_age_at_start"] = (
        pd.to_numeric(stints["tyre_age_at_start"], errors="coerce").fillna(0)
    )
    stints = stints.dropna(subset=["driver_number", "stint_number", "lap_start", "lap_end"])

    # Identify each driver's final stint so its last lap is NOT flagged as an in-lap
    max_stint = stints.groupby("driver_number")["stint_number"].transform("max")
    stints["is_non_final_stint"] = stints["stint_number"] < max_stint

    # Build lookup rows for every (driver_number, lap_number) covered by a stint
    rows: list[dict[str, Any]] = []
    for row in stints.itertuples(index=False):
        drv = int(row.driver_number)
        stint_num = int(row.stint_number)
        start_lap = int(row.lap_start)
        end_lap = int(row.lap_end)
        age_start = float(row.tyre_age_at_start)
        compound = str(row.compound).upper().strip() if pd.notna(row.compound) else None
        non_final = bool(row.is_non_final_stint)

        for lap_num in range(start_lap, end_lap + 1):
            rows.append(
                {
                    "driver_number": drv,
                    "lap_number": lap_num,
                    "Stint": stint_num,
                    "Compound": compound,
                    # Match FastF1 TyreLife convention: fresh tyre lap 1 -> TyreLife = 1
                    "TyreLife": age_start + (lap_num - start_lap) + 1.0,
                    "FreshTyre": age_start == 0,
                    "is_stint_end_inlap": non_final and (lap_num == end_lap),
                }
            )

    stint_map = pd.DataFrame(rows)
    if not stint_map.empty:
        # Keep the latest stint entry if any duplicate (driver_number, lap_number) exists
        stint_map = stint_map.drop_duplicates(
            subset=["driver_number", "lap_number"], keep="last"
        )

    merged = laps_df.merge(stint_map, on=["driver_number", "lap_number"], how="left")
    return merged


def process_session(
    year: int,
    circuit_key: str,
    event_name: str,
    round_number: int,
    session_meta: dict[str, Any],
    session_http: requests.Session,
) -> pd.DataFrame:
    """Fetch, clean, weather-merge, and fuel-correct one OpenF1 race session."""
    session_key = int(session_meta["session_key"])
    prefix = f"{year}_{circuit_key.lower()}_{session_key}"

    laps_raw = fetch_json_cached("laps", {"session_key": session_key}, f"{prefix}_laps", session_http)
    stints_raw = fetch_json_cached("stints", {"session_key": session_key}, f"{prefix}_stints", session_http)
    weather_raw = fetch_json_cached("weather", {"session_key": session_key}, f"{prefix}_weather", session_http)
    drivers_raw = fetch_json_cached("drivers", {"session_key": session_key}, f"{prefix}_drivers", session_http)

    if not laps_raw:
        raise ValueError("Empty /laps response.")
    if not stints_raw:
        raise ValueError("Empty /stints response.")
    if not weather_raw:
        raise ValueError("Empty /weather response.")

    laps = pd.DataFrame(laps_raw)
    stints = pd.DataFrame(stints_raw)
    weather = pd.DataFrame(weather_raw)
    drivers = pd.DataFrame(drivers_raw)

    # Determine full scheduled/completed race laps before filtering
    laps["lap_number"] = pd.to_numeric(laps["lap_number"], errors="coerce")
    laps["driver_number"] = pd.to_numeric(laps["driver_number"], errors="coerce")
    laps = laps.dropna(subset=["driver_number", "lap_number"]).copy()
    laps["driver_number"] = laps["driver_number"].astype(int)
    laps["lap_number"] = laps["lap_number"].astype(int)
    total_laps = int(laps["lap_number"].max())

    # Attach driver acronym & team name if available
    if not drivers.empty and {"driver_number", "name_acronym"}.issubset(drivers.columns):
        drv_lookup = (
            drivers[["driver_number", "name_acronym", "team_name"]]
            .dropna(subset=["driver_number"])
            .drop_duplicates(subset=["driver_number"], keep="last")
            .copy()
        )
        drv_lookup["driver_number"] = drv_lookup["driver_number"].astype(int)
        laps = laps.merge(drv_lookup, on="driver_number", how="left")
        laps["Driver"] = laps["name_acronym"].fillna(laps["driver_number"].astype(str))
        laps["Team"] = laps["team_name"].fillna("Unknown")
    else:
        laps["Driver"] = laps["driver_number"].astype(str)
        laps["Team"] = "Unknown"

    # Sort laps per driver so next-lap pit-out check is exact
    laps = laps.sort_values(["driver_number", "lap_number"]).reset_index(drop=True)
    laps["is_pit_out_lap"] = laps["is_pit_out_lap"].fillna(False).astype(bool)

    # Flag lap immediately preceding a pit out-lap (pit in-lap)
    next_driver = laps["driver_number"].shift(-1)
    next_lap_num = laps["lap_number"].shift(-1)
    next_is_out = laps["is_pit_out_lap"].shift(-1).fillna(False).astype(bool)
    laps["is_next_pit_out"] = (
        (next_driver == laps["driver_number"])
        & (next_lap_num == laps["lap_number"] + 1)
        & next_is_out
    )

    # Map stint info (Compound, Stint, TyreLife, FreshTyre, is_stint_end_inlap)
    laps = map_stints_to_laps(laps, stints)
    laps["is_stint_end_inlap"] = laps["is_stint_end_inlap"].fillna(False).astype(bool)

    # Drop pit out-laps and pit in-laps (either flagged by next pit-out OR end of non-final stint)
    laps = laps[
        (~laps["is_pit_out_lap"])
        & (~laps["is_next_pit_out"])
        & (~laps["is_stint_end_inlap"])
    ].copy()

    # Convert lap duration and parse timestamp
    laps["lap_time_sec"] = pd.to_numeric(laps["lap_duration"], errors="coerce")
    laps["lap_timestamp"] = pd.to_datetime(laps["date_start"], format="ISO8601", utc=True, errors="coerce")

    # Drop rows with missing essentials
    laps = laps.dropna(subset=["lap_time_sec", "TyreLife", "Compound", "lap_timestamp"]).copy()

    # Keep only dry slick compounds
    laps["Compound"] = laps["Compound"].astype(str).str.upper().str.strip()
    non_dry_count = int((~laps["Compound"].isin(DRY_COMPOUNDS)).sum())
    if non_dry_count > 0:
        print(f"    Dropped {non_dry_count} non-dry compound laps.")
    laps = laps[laps["Compound"].isin(DRY_COMPOUNDS)].copy()

    if laps.empty:
        raise ValueError("No dry laps remain after pit/compound filtering.")

    # Drop obvious outliers (> 107% of race median lap time) to mimic pick_quicklaps()
    median_lap = float(laps["lap_time_sec"].median())
    threshold = median_lap * QUICKLAP_THRESHOLD
    before_outliers = len(laps)
    laps = laps[(laps["lap_time_sec"] > 0) & (laps["lap_time_sec"] <= threshold)].copy()
    dropped_outliers = before_outliers - len(laps)
    print(
        f"    Median lap={median_lap:.2f}s | 107% cutoff={threshold:.2f}s | "
        f"dropped {dropped_outliers} outlier laps."
    )

    if laps.empty:
        raise ValueError("No laps remain after 107% outlier filtering.")

    # Prepare weather data and merge via pd.merge_asof on timestamp
    weather["weather_timestamp"] = pd.to_datetime(
        weather["date"], format="ISO8601", utc=True, errors="coerce"
    )
    weather = weather.rename(
        columns={
            "track_temperature": "TrackTemp",
            "air_temperature": "AirTemp",
            "humidity": "Humidity",
            "wind_speed": "WindSpeed",
            "rainfall": "Rainfall",
        }
    )
    weather_cols = ["TrackTemp", "AirTemp", "Humidity", "WindSpeed", "Rainfall"]
    for col in weather_cols:
        weather[col] = pd.to_numeric(weather[col], errors="coerce")

    weather = (
        weather[["weather_timestamp"] + weather_cols]
        .dropna(subset=["weather_timestamp"])
        .sort_values("weather_timestamp")
        .reset_index(drop=True)
    )

    # Normalize timestamp precision so merge_asof dtypes always match
    laps["lap_timestamp"] = laps["lap_timestamp"].astype("datetime64[ns, UTC]")
    weather["weather_timestamp"] = weather["weather_timestamp"].astype("datetime64[ns, UTC]")
    laps = laps.sort_values("lap_timestamp").reset_index(drop=True)

    merged = pd.merge_asof(
        laps,
        weather,
        left_on="lap_timestamp",
        right_on="weather_timestamp",
        direction="backward",
    )
    if merged[weather_cols].isna().any().any():
        merged = pd.merge_asof(
            laps,
            weather,
            left_on="lap_timestamp",
            right_on="weather_timestamp",
            direction="nearest",
        )

    merged["Rainfall"] = merged["Rainfall"].fillna(0).astype(float) > 0
    rain_laps = int(merged["Rainfall"].sum())
    if rain_laps > 0:
        print(f"    WARNING: {rain_laps} dry-compound laps occurred during Rainfall=True.")

    # Fuel-corrected lap time (0.033 s/lap penalty for remaining fuel load)
    merged["LapNumber"] = merged["lap_number"].astype(int)
    remaining_laps = (total_laps - merged["LapNumber"]).clip(lower=0)
    merged["fuel_corrected_lap_time"] = (
        merged["lap_time_sec"] - FUEL_PENALTY_PER_LAP * remaining_laps
    )

    # Compute elapsed session seconds relative to session start
    session_start = pd.to_datetime(
        session_meta.get("date_start"), format="ISO8601", utc=True, errors="coerce"
    )
    if pd.notna(session_start):
        merged["SessionTimeSec"] = (merged["lap_timestamp"] - session_start).dt.total_seconds()
    else:
        t0 = merged["lap_timestamp"].min()
        merged["SessionTimeSec"] = (merged["lap_timestamp"] - t0).dt.total_seconds()

    merged["Season"] = year
    merged["Circuit"] = circuit_key
    merged["EventName"] = event_name
    merged["RoundNumber"] = round_number
    merged["TotalLaps"] = total_laps
    merged["Stint"] = merged["Stint"].astype("Int64")
    merged["TyreLife"] = merged["TyreLife"].astype(float)
    merged["FreshTyre"] = merged["FreshTyre"].astype(bool)

    output_cols = [
        "Season",
        "Circuit",
        "EventName",
        "RoundNumber",
        "Driver",
        "driver_number",
        "Team",
        "LapNumber",
        "TotalLaps",
        "Stint",
        "Compound",
        "TyreLife",
        "FreshTyre",
        "SessionTimeSec",
        "TrackTemp",
        "AirTemp",
        "Humidity",
        "WindSpeed",
        "Rainfall",
        "lap_time_sec",
        "fuel_corrected_lap_time",
    ]
    return merged[output_cols].sort_values(["Driver", "LapNumber"]).reset_index(drop=True)


def print_summary(df: pd.DataFrame) -> None:
    """Print clean summary statistics for the combined processed dataset."""
    pd.set_option("display.max_columns", None)
    pd.set_option("display.width", 180)

    print("\n" + "=" * 72)
    print("PROCESSED F1 LAPS DATASET SUMMARY (OpenF1 API)")
    print("=" * 72)

    print(f"\nShape: {df.shape[0]} rows x {df.shape[1]} columns")

    print("\nRows per race / circuit:")
    race_counts = (
        df.groupby(["Season", "Circuit", "EventName"], sort=True)
        .agg(
            rows=("lap_time_sec", "size"),
            drivers=("Driver", "nunique"),
            avg_track_temp=("TrackTemp", "mean"),
            rain_laps=("Rainfall", "sum"),
        )
        .reset_index()
    )
    print(race_counts.to_string(index=False))

    print("\nCompound counts (SOFT, MEDIUM, HARD):")
    compound_counts = df["Compound"].value_counts().reindex(DRY_COMPOUNDS, fill_value=0)
    for compound, count in compound_counts.items():
        pct = 100.0 * count / len(df) if len(df) else 0.0
        print(f"  {compound:<8}: {count:>5} ({pct:.1f}%)")

    print("\nMissing value counts:")
    print(df.isna().sum().to_string())

    print("\nSample 5 rows:")
    sample_cols = [
        "Season",
        "Circuit",
        "Driver",
        "LapNumber",
        "Stint",
        "Compound",
        "TyreLife",
        "TrackTemp",
        "AirTemp",
        "Humidity",
        "WindSpeed",
        "lap_time_sec",
        "fuel_corrected_lap_time",
    ]
    print(df[sample_cols].head(5).to_string(index=False))
    print("=" * 72)


def main() -> int:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    session_http = requests.Session()
    session_http.headers.update({"Accept": "application/json"})

    all_races: list[pd.DataFrame] = []
    succeeded: list[str] = []
    failed: list[tuple[str, str]] = []

    total_expected = len(SEASONS) * len(CIRCUITS)
    print(f"Fetching {total_expected} race sessions from OpenF1 API (cache: '{CACHE_DIR}')...")

    for year in SEASONS:
        try:
            sessions_for_year = fetch_json_cached(
                "sessions",
                {"year": year, "session_type": "Race"},
                f"sessions_{year}_race",
                session_http,
            )
            # Derive chronological round numbers across the season's Race sessions
            sorted_races = sorted(
                [s for s in sessions_for_year if s.get("session_name") == "Race"],
                key=lambda s: str(s.get("date_start", "")),
            )
            round_map = {
                int(s["session_key"]): idx + 1 for idx, s in enumerate(sorted_races)
            }
        except Exception as exc:
            for _, _, event_name in CIRCUITS:
                failed.append((f"{year} {event_name}", f"sessions fetch failed: {exc}"))
            print(f"  FAILED loading {year} schedule: {exc}")
            continue

        for circuit_key, country_match, event_name in CIRCUITS:
            label = f"{year} {event_name}"
            print(f"\n--> Loading {label} ...")
            try:
                session_meta = find_race_session(sessions_for_year, year, circuit_key, country_match)
                round_number = round_map.get(int(session_meta["session_key"]), 0)
                race_df = process_session(
                    year=year,
                    circuit_key=circuit_key,
                    event_name=event_name,
                    round_number=round_number,
                    session_meta=session_meta,
                    session_http=session_http,
                )
                all_races.append(race_df)
                succeeded.append(label)
                print(
                    f"    OK (session_key={session_meta['session_key']}): {len(race_df)} clean dry laps | "
                    f"mean lap={race_df['lap_time_sec'].mean():.2f}s | "
                    f"mean fuel-corr={race_df['fuel_corrected_lap_time'].mean():.2f}s"
                )
            except Exception as exc:
                failed.append((label, str(exc)))
                print(f"    FAILED: {label} -> {type(exc).__name__}: {exc}")

    print(f"\nCompleted: {len(succeeded)}/{total_expected} sessions succeeded.")
    if failed:
        print("Failed sessions:")
        for label, err in failed:
            print(f"  - {label}: {err}")

    if not all_races:
        print("ERROR: No sessions succeeded. Nothing written.", file=sys.stderr)
        return 1

    combined = pd.concat(all_races, ignore_index=True)
    combined = combined.sort_values(
        ["Season", "RoundNumber", "Driver", "LapNumber"]
    ).reset_index(drop=True)

    combined.to_parquet(OUTPUT_PATH, index=False, engine="pyarrow")
    print(f"\nSaved combined dataset to '{OUTPUT_PATH}' ({OUTPUT_PATH.stat().st_size / 1024:.1f} KB).")

    print_summary(combined)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

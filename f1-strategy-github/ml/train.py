"""Step 2 (v2): Weather ablation, monotonic TyreLife physics & regularization comparison."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBRegressor

DATA_PATH = Path("data/processed_laps.parquet")
ARTIFACTS_DIR = Path("backend/model_artifacts")

NUMERIC_SET_A = [
    "TyreLife",
    "Stint",
    "FreshTyre",
    "TrackTemp",
    "AirTemp",
    "Humidity",
    "WindSpeed",
]
NUMERIC_SET_B = [
    "TyreLife",
    "Stint",
    "FreshTyre",
]
CATEGORICAL_FEATURES = ["Compound", "Circuit"]

TARGET_COL = "deg_delta_sec"
DRY_COMPOUNDS = ["SOFT", "MEDIUM", "HARD"]
TEST_RACES = [
    (2025, "Bahrain"),
    (2025, "Italy"),
]
DELTA_MIN = -0.5
DELTA_MAX = 6.0

XGB_REGULARIZED_PARAMS: dict[str, Any] = {
    "n_estimators": 250,
    "max_depth": 3,
    "min_child_weight": 15,
    "reg_lambda": 10.0,
    "learning_rate": 0.03,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "random_state": 42,
    "n_jobs": -1,
    "objective": "reg:squarederror",
}


def load_and_engineer(path: Path) -> tuple[pd.DataFrame, dict[str, int]]:
    """Load processed laps, filter to dry laps, and compute deg_delta_sec target."""
    df = pd.read_parquet(path)
    total_raw = len(df)

    # Strictly dry laps
    df = df[df["Rainfall"] == False].copy()  # noqa: E712
    after_dry = len(df)

    # Clean numeric types
    df["FreshTyre"] = df["FreshTyre"].astype(int)
    df["Stint"] = pd.to_numeric(df["Stint"], errors="coerce").astype(float)
    df["TyreLife"] = pd.to_numeric(df["TyreLife"], errors="coerce").astype(float)
    for col in ["TrackTemp", "AirTemp", "Humidity", "WindSpeed", "fuel_corrected_lap_time"]:
        df[col] = pd.to_numeric(df[col], errors="coerce").astype(float)

    required_cols = NUMERIC_SET_A + CATEGORICAL_FEATURES + ["fuel_corrected_lap_time"]
    df = df.dropna(subset=required_cols).copy()
    after_dropna = len(df)

    # Driver baseline pace: 10th-percentile fuel_corrected_lap_time per (Season, Circuit, Driver)
    baseline = (
        df.groupby(["Season", "Circuit", "Driver"])["fuel_corrected_lap_time"]
        .transform(lambda s: np.percentile(s, 10))
    )
    df["driver_baseline_pace"] = baseline
    df[TARGET_COL] = df["fuel_corrected_lap_time"] - df["driver_baseline_pace"]

    # Filter extreme residual outliers
    mask = (df[TARGET_COL] >= DELTA_MIN) & (df[TARGET_COL] <= DELTA_MAX)
    df = df[mask].reset_index(drop=True)
    after_clip = len(df)

    counts = {
        "raw_rows": total_raw,
        "after_dry_filter": after_dry,
        "dropped_rain_laps": total_raw - after_dry,
        "after_dropna": after_dropna,
        "after_outlier_filter": after_clip,
        "dropped_deg_outliers": after_dropna - after_clip,
    }
    return df, counts


def build_ridge_pipeline(numeric_cols: list[str]) -> Pipeline:
    """Scaled numerics + OHE categoricals + Ridge baseline."""
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), numeric_cols),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                CATEGORICAL_FEATURES,
            ),
        ]
    )
    return Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("model", Ridge(alpha=1.0)),
        ]
    )


def build_xgb_pipeline(
    numeric_cols: list[str],
    train_df: pd.DataFrame,
    monotone_tyre_life: bool = False,
) -> Pipeline:
    """Passthrough numerics + OHE categoricals + regularized XGBRegressor."""
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", "passthrough", numeric_cols),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                CATEGORICAL_FEATURES,
            ),
        ]
    )
    params = dict(XGB_REGULARIZED_PARAMS)
    if monotone_tyre_life:
        # Compute exact encoded feature count so TyreLife (index 0) is constrained to +1
        n_cat = sum(train_df[col].nunique() for col in CATEGORICAL_FEATURES)
        n_total = len(numeric_cols) + n_cat
        params["monotone_constraints"] = (1,) + (0,) * (n_total - 1)

    return Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("model", XGBRegressor(**params)),
        ]
    )


def evaluate_predictions(
    test_df: pd.DataFrame,
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> dict[str, Any]:
    """Compute overall, per-compound, and per-race metrics."""
    overall = {
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "rmse": float(root_mean_squared_error(y_true, y_pred)),
        "r2": float(r2_score(y_true, y_pred)),
    }

    by_compound: dict[str, dict[str, Any]] = {}
    for comp in DRY_COMPOUNDS:
        mask = (test_df["Compound"] == comp).to_numpy()
        if mask.any():
            by_compound[comp] = {
                "mae": float(mean_absolute_error(y_true[mask], y_pred[mask])),
                "rmse": float(root_mean_squared_error(y_true[mask], y_pred[mask])),
                "count": int(mask.sum()),
            }

    by_race: dict[str, dict[str, Any]] = {}
    for year, circuit in TEST_RACES:
        label = f"{year} {circuit}"
        mask = ((test_df["Season"] == year) & (test_df["Circuit"] == circuit)).to_numpy()
        if mask.any():
            by_race[label] = {
                "mae": float(mean_absolute_error(y_true[mask], y_pred[mask])),
                "rmse": float(root_mean_squared_error(y_true[mask], y_pred[mask])),
                "r2": float(r2_score(y_true[mask], y_pred[mask])),
                "count": int(mask.sum()),
            }

    return {
        "overall": overall,
        "by_compound": by_compound,
        "by_race": by_race,
    }


def extract_encoded_feature_names(pipeline: Pipeline) -> list[str]:
    """Return clean feature names produced by the ColumnTransformer."""
    preprocessor: ColumnTransformer = pipeline.named_steps["preprocessor"]
    return [
        name.replace("num__", "").replace("cat__", "")
        for name in preprocessor.get_feature_names_out()
    ]


def build_circuit_baselines(df: pd.DataFrame) -> dict[str, dict[str, Any]]:
    """Compute per-circuit baseline pace, typical race laps, and weather stats."""
    baselines: dict[str, dict[str, Any]] = {}
    for circuit, grp in df.groupby("Circuit", sort=True):
        driver_bases = grp.groupby(["Season", "Driver"])["driver_baseline_pace"].first()
        compound_max_life = (
            grp.groupby("Compound")["TyreLife"]
            .quantile(0.95)
            .reindex(DRY_COMPOUNDS)
            .dropna()
            .to_dict()
        )
        baselines[str(circuit)] = {
            "median_baseline_pace_sec": round(float(driver_bases.median()), 3),
            "mean_baseline_pace_sec": round(float(driver_bases.mean()), 3),
            "typical_total_laps": int(round(float(grp["TotalLaps"].median()))),
            "avg_track_temp": round(float(grp["TrackTemp"].mean()), 2),
            "avg_air_temp": round(float(grp["AirTemp"].mean()), 2),
            "avg_humidity": round(float(grp["Humidity"].mean()), 2),
            "avg_wind_speed": round(float(grp["WindSpeed"].mean()), 2),
            "seasons_included": sorted(int(y) for y in grp["Season"].unique()),
            "sample_laps": int(len(grp)),
            "p95_tyre_life_by_compound": {
                k: round(float(v), 1) for k, v in compound_max_life.items()
            },
        }
    return baselines


def verify_monotonic_curves(
    pipeline: Pipeline,
    feature_cols: list[str],
    circuit_baselines: dict[str, dict[str, Any]],
    circuit: str = "Bahrain",
    stint: float = 2.0,
) -> dict[str, dict[str, Any]]:
    """Verify TyreLife 1..30 deg_delta_sec curves are non-decreasing for each compound."""
    base_info = circuit_baselines[circuit]
    tyre_lives = list(range(1, 31))
    sample_points = [1, 8, 15, 22, 30]
    verification: dict[str, dict[str, Any]] = {}

    print(f"\nMonotonicity Check — {circuit}, Stint={int(stint)}, FreshTyre=1 (TyreLife 1 → 30):")
    print(f"  {'Compound':<10} {'Non-Decr?':<11} {'L1':>7} {'L8':>7} {'L15':>7} {'L22':>7} {'L30':>7} {'Total Δ':>9}")
    print(f"  {'-' * 68}")

    for comp in DRY_COMPOUNDS:
        rows = []
        for tl in tyre_lives:
            row = {
                "TyreLife": float(tl),
                "Stint": float(stint),
                "FreshTyre": 1,
                "Compound": comp,
                "Circuit": circuit,
            }
            if "TrackTemp" in feature_cols:
                row.update(
                    {
                        "TrackTemp": base_info["avg_track_temp"],
                        "AirTemp": base_info["avg_air_temp"],
                        "Humidity": base_info["avg_humidity"],
                        "WindSpeed": base_info["avg_wind_speed"],
                    }
                )
            rows.append(row)

        curve_df = pd.DataFrame(rows)[feature_cols]
        preds = pipeline.predict(curve_df)
        diffs = np.diff(preds)
        non_decreasing = bool(np.all(diffs >= -1e-6))
        strict_increase = bool(preds[-1] > preds[0])
        pts = {f"L{tl}": round(float(preds[tl - 1]), 4) for tl in sample_points}
        total_delta = float(preds[-1] - preds[0])

        verification[comp] = {
            "non_decreasing": non_decreasing,
            "net_positive_slope": strict_increase,
            "min_step_diff": round(float(diffs.min()), 6),
            "total_delta_1_to_30": round(total_delta, 4),
            "samples": pts,
        }
        status = "YES" if non_decreasing else f"NO ({diffs.min():+.3f})"
        print(
            f"  {comp:<10} {status:<11} "
            f"{pts['L1']:>7.3f} {pts['L8']:>7.3f} {pts['L15']:>7.3f} "
            f"{pts['L22']:>7.3f} {pts['L30']:>7.3f} {total_delta:>+9.3f}"
        )

    return verification


def print_comparison_report(
    counts: dict[str, int],
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    model_results: dict[str, dict[str, Any]],
    winner_name: str,
    importances: list[dict[str, Any]] | None,
) -> None:
    """Print side-by-side comparison across all evaluated models."""
    names = list(model_results.keys())

    print("=" * 78)
    print("F1 TIRE DEGRADATION — WEATHER ABLATION & MONOTONIC CONSTRAINTS (STEP 2 v2)")
    print("=" * 78)

    print("\nData & Split Summary:")
    print(
        f"  Raw={counts['raw_rows']} | Dry={counts['after_dry_filter']} | "
        f"Filtered [{DELTA_MIN}, {DELTA_MAX}]s={counts['after_outlier_filter']}"
    )
    print(f"  Train: {len(train_df)} rows (6 sessions) | Test: {len(test_df)} rows (2025 Bahrain & 2025 Italy)")

    print("\nOverall Held-Out Test Comparison:")
    print(f"  {'Model':<28} {'MAE (s)':>10} {'RMSE (s)':>10} {'R²':>10}")
    print(f"  {'-' * 62}")
    for name in names:
        ov = model_results[name]["overall"]
        marker = "  <-- BEST" if name == winner_name else ""
        print(f"  {name:<28} {ov['mae']:>10.4f} {ov['rmse']:>10.4f} {ov['r2']:>10.4f}{marker}")

    print("\nPer-Race Test Breakdown (MAE / RMSE / R²):")
    for year, circuit in TEST_RACES:
        label = f"{year} {circuit}"
        print(f"\n  {label} (n={model_results[names[0]]['by_race'][label]['count']}):")
        print(f"    {'Model':<28} {'MAE (s)':>10} {'RMSE (s)':>10} {'R²':>10}")
        print(f"    {'-' * 60}")
        for name in names:
            r = model_results[name]["by_race"][label]
            print(f"    {name:<28} {r['mae']:>10.4f} {r['rmse']:>10.4f} {r['r2']:>10.4f}")

    print("\nPer-Compound Test MAE (seconds):")
    header = f"  {'Compound':<10} {'Count':>7}" + "".join(f" {n[:18]:>19}" for n in names)
    print(header)
    print(f"  {'-' * (len(header) - 2)}")
    for comp in DRY_COMPOUNDS:
        cnt = model_results[names[0]]["by_compound"][comp]["count"]
        row = f"  {comp:<10} {cnt:>7}"
        for name in names:
            row += f" {model_results[name]['by_compound'][comp]['mae']:>19.4f}"
        print(row)

    if importances:
        print(f"\nFeature Importances — {winner_name} (gain-normalized):")
        for item in importances:
            bar = "#" * int(round(item["importance"] * 40))
            print(f"  {item['feature']:<22} {item['importance']:>7.4f}  {bar}")


def main() -> int:
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    df, counts = load_and_engineer(DATA_PATH)

    # Leak-free race-weekend split
    is_test = pd.Series(False, index=df.index)
    for year, circuit in TEST_RACES:
        is_test |= (df["Season"] == year) & (df["Circuit"] == circuit)

    train_df = df[~is_test].reset_index(drop=True)
    test_df = df[is_test].reset_index(drop=True)
    y_train = train_df[TARGET_COL].to_numpy()
    y_test = test_df[TARGET_COL].to_numpy()

    cols_set_a = NUMERIC_SET_A + CATEGORICAL_FEATURES
    cols_set_b = NUMERIC_SET_B + CATEGORICAL_FEATURES

    # Define the 3 models to compare side-by-side
    candidates: dict[str, tuple[Pipeline, list[str], dict[str, Any]]] = {
        "Ridge (Set B, no weather)": (
            build_ridge_pipeline(NUMERIC_SET_B),
            cols_set_b,
            {"numeric": NUMERIC_SET_B, "categorical": CATEGORICAL_FEATURES, "monotone_tyre_life": False},
        ),
        "XGBoost (Set A, weather)": (
            build_xgb_pipeline(NUMERIC_SET_A, train_df, monotone_tyre_life=False),
            cols_set_a,
            {"numeric": NUMERIC_SET_A, "categorical": CATEGORICAL_FEATURES, "monotone_tyre_life": False},
        ),
        "XGBoost (Set B + mono)": (
            build_xgb_pipeline(NUMERIC_SET_B, train_df, monotone_tyre_life=True),
            cols_set_b,
            {"numeric": NUMERIC_SET_B, "categorical": CATEGORICAL_FEATURES, "monotone_tyre_life": True},
        ),
    }

    model_results: dict[str, dict[str, Any]] = {}
    for name, (pipe, cols, _meta) in candidates.items():
        pipe.fit(train_df[cols], y_train)
        preds = pipe.predict(test_df[cols])
        model_results[name] = evaluate_predictions(test_df, y_test, preds)

    # Select winner by lowest overall held-out test RMSE
    winner_name = min(model_results, key=lambda n: model_results[n]["overall"]["rmse"])
    best_pipe, best_cols, best_meta = candidates[winner_name]
    feature_names = extract_encoded_feature_names(best_pipe)

    # Save winning pipeline
    joblib.dump(best_pipe, ARTIFACTS_DIR / "best_model.joblib")

    # Save feature importances if XGBoost won
    importances: list[dict[str, Any]] | None = None
    if winner_name.startswith("XGBoost"):
        xgb_model: XGBRegressor = best_pipe.named_steps["model"]
        importances = sorted(
            [
                {"feature": feat, "importance": round(float(score), 6)}
                for feat, score in zip(feature_names, xgb_model.feature_importances_)
            ],
            key=lambda x: x["importance"],
            reverse=True,
        )
        with (ARTIFACTS_DIR / "feature_importances.json").open("w", encoding="utf-8") as f:
            json.dump(importances, f, indent=2)

    # Save circuit baselines
    circuit_baselines = build_circuit_baselines(df)
    with (ARTIFACTS_DIR / "circuit_baselines.json").open("w", encoding="utf-8") as f:
        json.dump(circuit_baselines, f, indent=2)

    # Print comparison & verify monotonicity on winning model
    print_comparison_report(counts, train_df, test_df, model_results, winner_name, importances)
    mono_check = verify_monotonic_curves(best_pipe, best_cols, circuit_baselines, circuit="Bahrain", stint=2.0)
    print("=" * 78)

    # Save updated metrics.json
    metrics_payload = {
        "target": TARGET_COL,
        "target_definition": "fuel_corrected_lap_time - driver_10th_pct_fuel_corrected_lap_time_per_race",
        "outlier_bounds_sec": [DELTA_MIN, DELTA_MAX],
        "best_model": winner_name,
        "selection_metric": "lowest_test_rmse",
        "raw_features": {
            "numeric": best_meta["numeric"],
            "categorical": best_meta["categorical"],
        },
        "monotone_tyre_life": best_meta["monotone_tyre_life"],
        "xgb_params": XGB_REGULARIZED_PARAMS,
        "encoded_feature_names": feature_names,
        "data_counts": counts,
        "split": {
            "strategy": "leak_free_race_weekend_split",
            "train_rows": int(len(train_df)),
            "test_rows": int(len(test_df)),
            "train_races": [
                f"{y} {c}"
                for (y, c) in sorted(
                    train_df[["Season", "Circuit"]].drop_duplicates().itertuples(index=False, name=None)
                )
            ],
            "test_races": [f"{y} {c}" for y, c in TEST_RACES],
        },
        "models": model_results,
        "monotonicity_check_bahrain_stint2": mono_check,
    }
    with (ARTIFACTS_DIR / "metrics.json").open("w", encoding="utf-8") as f:
        json.dump(metrics_payload, f, indent=2)

    print(f"\nSaved artifacts to '{ARTIFACTS_DIR}/':")
    for p in sorted(ARTIFACTS_DIR.glob("*")):
        print(f"  - {p.name} ({p.stat().st_size / 1024:.1f} KB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

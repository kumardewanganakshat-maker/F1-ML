"""Step 3: Tire degradation curve prediction & pit-window strategy optimizer."""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
ARTIFACTS_DIR = REPO_ROOT / "backend" / "model_artifacts"

DRY_COMPOUNDS = ["SOFT", "MEDIUM", "HARD"]
DEFAULT_PIT_LOSS_SEC: dict[str, float] = {
    "Bahrain": 22.0,
    "Spain": 22.5,
    "Britain": 20.5,
    "Italy": 24.0,
}

MIN_STINT_LAPS = 8

ONE_STOP_SEQUENCES: list[tuple[str, str]] = [
    ("MEDIUM", "HARD"),
    ("SOFT", "HARD"),
    ("HARD", "MEDIUM"),
    ("SOFT", "MEDIUM"),
    ("MEDIUM", "SOFT"),
    ("HARD", "SOFT"),
]

TWO_STOP_SEQUENCES: list[tuple[str, str, str]] = [
    ("SOFT", "MEDIUM", "HARD"),
    ("MEDIUM", "HARD", "MEDIUM"),
    ("MEDIUM", "MEDIUM", "HARD"),
    ("SOFT", "HARD", "MEDIUM"),
    ("SOFT", "SOFT", "HARD"),
    ("HARD", "MEDIUM", "HARD"),
]


@lru_cache(maxsize=1)
def load_artifacts() -> dict[str, Any]:
    """Load and cache trained pipeline + metadata JSONs from backend/model_artifacts."""
    model_path = ARTIFACTS_DIR / "best_model.joblib"
    baselines_path = ARTIFACTS_DIR / "circuit_baselines.json"
    metrics_path = ARTIFACTS_DIR / "metrics.json"
    importances_path = ARTIFACTS_DIR / "feature_importances.json"

    if not model_path.exists():
        raise FileNotFoundError(f"Model artifact not found: {model_path}")
    if not baselines_path.exists():
        raise FileNotFoundError(f"Circuit baselines not found: {baselines_path}")

    model = joblib.load(model_path)
    with baselines_path.open("r", encoding="utf-8") as f:
        circuit_baselines = json.load(f)

    metrics: dict[str, Any] = {}
    if metrics_path.exists():
        with metrics_path.open("r", encoding="utf-8") as f:
            metrics = json.load(f)

    feature_importances: list[dict[str, Any]] = []
    if importances_path.exists():
        with importances_path.open("r", encoding="utf-8") as f:
            feature_importances = json.load(f)

    raw_features = metrics.get("raw_features", {})
    numeric_cols = raw_features.get("numeric", ["TyreLife", "Stint", "FreshTyre"])
    categorical_cols = raw_features.get("categorical", ["Compound", "Circuit"])
    feature_cols = numeric_cols + categorical_cols

    return {
        "model": model,
        "circuit_baselines": circuit_baselines,
        "metrics": metrics,
        "feature_importances": feature_importances,
        "feature_cols": feature_cols,
        "uses_weather": "TrackTemp" in feature_cols,
    }


def _validate_circuit(circuit: str, baselines: dict[str, Any]) -> str:
    """Validate circuit name (case-insensitive match to canonical key)."""
    canonical = {k.lower(): k for k in baselines}
    key = circuit.strip().lower()
    if key not in canonical:
        supported = ", ".join(sorted(baselines.keys()))
        raise ValueError(f"Unknown circuit '{circuit}'. Supported circuits: {supported}.")
    return canonical[key]


def _default_pit_loss(circuit: str) -> float:
    return float(DEFAULT_PIT_LOSS_SEC.get(circuit, 22.5))


def _build_feature_row(
    circuit: str,
    compound: str,
    stint: int,
    tyre_life: int,
    fresh_tyre: bool,
    baseline_info: dict[str, Any],
    uses_weather: bool,
) -> dict[str, Any]:
    row: dict[str, Any] = {
        "TyreLife": float(tyre_life),
        "Stint": float(stint),
        "FreshTyre": int(bool(fresh_tyre)),
        "Compound": compound,
        "Circuit": circuit,
    }
    if uses_weather:
        row.update(
            {
                "TrackTemp": float(baseline_info["avg_track_temp"]),
                "AirTemp": float(baseline_info["avg_air_temp"]),
                "Humidity": float(baseline_info["avg_humidity"]),
                "WindSpeed": float(baseline_info["avg_wind_speed"]),
            }
        )
    return row


def get_circuits_info() -> list[dict[str, Any]]:
    """Return available circuits with baseline pace, typical laps, weather & pit loss."""
    artifacts = load_artifacts()
    baselines = artifacts["circuit_baselines"]
    out: list[dict[str, Any]] = []
    for name in sorted(baselines.keys()):
        info = baselines[name]
        out.append(
            {
                "circuit": name,
                "typical_total_laps": info["typical_total_laps"],
                "median_baseline_pace_sec": info["median_baseline_pace_sec"],
                "default_pit_loss_sec": _default_pit_loss(name),
                "avg_track_temp": info["avg_track_temp"],
                "avg_air_temp": info["avg_air_temp"],
                "avg_humidity": info["avg_humidity"],
                "avg_wind_speed": info["avg_wind_speed"],
                "p95_tyre_life_by_compound": info.get("p95_tyre_life_by_compound", {}),
                "sample_laps": info.get("sample_laps", 0),
                "seasons_included": info.get("seasons_included", []),
            }
        )
    return out


def predict_degradation_curves(
    circuit: str,
    stint: int = 1,
    fresh_tyre: bool = True,
    max_laps: int = 35,
) -> dict[str, Any]:
    """Predict deg_delta_sec for TyreLife=1..max_laps across SOFT, MEDIUM, and HARD."""
    artifacts = load_artifacts()
    baselines = artifacts["circuit_baselines"]
    circuit_key = _validate_circuit(circuit, baselines)
    if stint < 1 or stint > 6:
        raise ValueError("stint must be between 1 and 6.")
    if max_laps < 1 or max_laps > 70:
        raise ValueError("max_laps must be between 1 and 70.")

    base_info = baselines[circuit_key]
    uses_weather = artifacts["uses_weather"]
    feature_cols = artifacts["feature_cols"]
    model = artifacts["model"]

    rows: list[dict[str, Any]] = []
    for comp in DRY_COMPOUNDS:
        for tl in range(1, max_laps + 1):
            rows.append(
                _build_feature_row(
                    circuit=circuit_key,
                    compound=comp,
                    stint=stint,
                    tyre_life=tl,
                    fresh_tyre=fresh_tyre,
                    baseline_info=base_info,
                    uses_weather=uses_weather,
                )
            )

    df = pd.DataFrame(rows)[feature_cols]
    preds = model.predict(df)

    curves: dict[str, list[float]] = {}
    for idx, comp in enumerate(DRY_COMPOUNDS):
        start = idx * max_laps
        end = start + max_laps
        curves[comp] = [round(float(v), 4) for v in preds[start:end]]

    points = [
        {
            "tyre_life": tl,
            "SOFT": curves["SOFT"][tl - 1],
            "MEDIUM": curves["MEDIUM"][tl - 1],
            "HARD": curves["HARD"][tl - 1],
        }
        for tl in range(1, max_laps + 1)
    ]

    return {
        "circuit": circuit_key,
        "stint": stint,
        "fresh_tyre": bool(fresh_tyre),
        "max_laps": max_laps,
        "baseline_pace_sec": float(base_info["median_baseline_pace_sec"]),
        "curves": curves,
        "points": points,
    }


def simulate_strategy(
    circuit: str,
    stints: list[dict[str, Any]],
    total_laps: int | None = None,
    pit_loss_sec: float | None = None,
    neutral_stint: int | None = 2,
) -> dict[str, Any]:
    """Simulate lap-by-lap pace and total race time for a given stint plan.

    When ``neutral_stint`` is set (default ``2``), the model's ``Stint`` input is
    held constant across stints so residual fuel/track-evolution effects baked
    into ``Stint`` do not bias pit-window timing toward artificially early stops.
    """
    artifacts = load_artifacts()
    baselines = artifacts["circuit_baselines"]
    circuit_key = _validate_circuit(circuit, baselines)

    if not stints:
        raise ValueError("stints list cannot be empty.")

    normalized_stints: list[dict[str, Any]] = []
    lap_sum = 0
    for idx, s in enumerate(stints, start=1):
        comp = str(s.get("compound", "")).upper().strip()
        if comp not in DRY_COMPOUNDS:
            raise ValueError(f"Invalid compound '{comp}' in stint {idx}. Must be one of {DRY_COMPOUNDS}.")
        laps = int(s.get("laps", 0))
        if laps < 1:
            raise ValueError(f"Stint {idx} must have at least 1 lap.")
        fresh = bool(s.get("fresh_tyre", True))
        normalized_stints.append(
            {
                "stint": idx,
                "compound": comp,
                "laps": laps,
                "fresh_tyre": fresh,
            }
        )
        lap_sum += laps

    if total_laps is not None and lap_sum != int(total_laps):
        raise ValueError(
            f"Stint laps sum ({lap_sum}) does not equal total_laps ({total_laps})."
        )
    effective_total_laps = int(total_laps) if total_laps is not None else lap_sum

    base_info = baselines[circuit_key]
    baseline_pace = float(base_info["median_baseline_pace_sec"])
    pit_loss = float(pit_loss_sec) if pit_loss_sec is not None else _default_pit_loss(circuit_key)
    uses_weather = artifacts["uses_weather"]
    feature_cols = artifacts["feature_cols"]
    model = artifacts["model"]

    # Build one batch DataFrame for all laps in the race
    rows: list[dict[str, Any]] = []
    lap_meta: list[tuple[int, int, str, int]] = []
    pit_laps: list[int] = []
    current_lap = 0

    for idx, s in enumerate(normalized_stints):
        start_lap = current_lap + 1
        model_stint = int(neutral_stint) if neutral_stint is not None else s["stint"]
        for tl in range(1, s["laps"] + 1):
            current_lap += 1
            rows.append(
                _build_feature_row(
                    circuit=circuit_key,
                    compound=s["compound"],
                    stint=model_stint,
                    tyre_life=tl,
                    fresh_tyre=s["fresh_tyre"],
                    baseline_info=base_info,
                    uses_weather=uses_weather,
                )
            )
            lap_meta.append((current_lap, s["stint"], s["compound"], tl))
        s["start_lap"] = start_lap
        s["end_lap"] = current_lap
        if idx < len(normalized_stints) - 1:
            pit_laps.append(current_lap)

    preds = model.predict(pd.DataFrame(rows)[feature_cols])

    lap_trace: list[dict[str, Any]] = []
    total_deg = 0.0
    for (lap_num, stint_num, comp, tl), deg in zip(lap_meta, preds):
        deg_f = float(deg)
        total_deg += deg_f
        lap_trace.append(
            {
                "lap": lap_num,
                "stint": stint_num,
                "compound": comp,
                "tyre_life": tl,
                "pred_deg_sec": round(deg_f, 4),
                "pred_lap_time_sec": round(baseline_pace + deg_f, 4),
            }
        )

    stops = len(normalized_stints) - 1
    pit_loss_total = stops * pit_loss
    total_race_time = baseline_pace * effective_total_laps + total_deg + pit_loss_total

    return {
        "circuit": circuit_key,
        "total_laps": effective_total_laps,
        "stops": stops,
        "pit_loss_per_stop_sec": round(pit_loss, 3),
        "pit_loss_total_sec": round(pit_loss_total, 3),
        "baseline_pace_sec": round(baseline_pace, 3),
        "total_deg_sec": round(total_deg, 3),
        "total_race_time_sec": round(total_race_time, 3),
        "pit_laps": pit_laps,
        "neutral_stint": neutral_stint,
        "stints": normalized_stints,
        "laps": lap_trace,
    }


def _build_cum_deg_table(
    circuit: str,
    max_laps: int,
    max_stints: int = 3,
    fresh_tyre: bool = True,
    neutral_stint: int | None = 2,
) -> dict[tuple[int, str], np.ndarray]:
    """Precompute cumulative deg_delta_sec[L] = sum_{tl=1..L} pred(stint, comp, tl)."""
    artifacts = load_artifacts()
    base_info = artifacts["circuit_baselines"][circuit]
    uses_weather = artifacts["uses_weather"]
    feature_cols = artifacts["feature_cols"]
    model = artifacts["model"]

    stint_values = [int(neutral_stint)] if neutral_stint is not None else list(range(1, max_stints + 1))

    rows: list[dict[str, Any]] = []
    keys: list[tuple[int, str]] = []
    for stint_num in stint_values:
        for comp in DRY_COMPOUNDS:
            keys.append((stint_num, comp))
            for tl in range(1, max_laps + 1):
                rows.append(
                    _build_feature_row(
                        circuit=circuit,
                        compound=comp,
                        stint=stint_num,
                        tyre_life=tl,
                        fresh_tyre=fresh_tyre,
                        baseline_info=base_info,
                        uses_weather=uses_weather,
                    )
                )

    # Single vectorized model prediction for the entire search space
    preds = model.predict(pd.DataFrame(rows)[feature_cols]).astype(float)
    cum_table: dict[tuple[int, str], np.ndarray] = {}
    for idx, key in enumerate(keys):
        start = idx * max_laps
        seg = preds[start : start + max_laps]
        # 1-indexed cumulative sum: index L holds sum of TyreLife 1..L
        cum_table[key] = np.concatenate(([0.0], np.cumsum(seg)))
    return cum_table


def find_optimal_strategies(
    circuit: str,
    total_laps: int | None = None,
    pit_loss_sec: float | None = None,
    top_n: int = 5,
    min_stint_laps: int = MIN_STINT_LAPS,
    neutral_stint: int | None = 2,
) -> dict[str, Any]:
    """Search valid 1-stop and 2-stop strategies and return top N fastest."""
    artifacts = load_artifacts()
    baselines = artifacts["circuit_baselines"]
    circuit_key = _validate_circuit(circuit, baselines)

    base_info = baselines[circuit_key]
    effective_total_laps = int(total_laps) if total_laps is not None else int(base_info["typical_total_laps"])
    baseline_pace = float(base_info["median_baseline_pace_sec"])
    pit_loss = float(pit_loss_sec) if pit_loss_sec is not None else _default_pit_loss(circuit_key)
    top_n = max(1, min(int(top_n), 25))

    if effective_total_laps < 2 * min_stint_laps:
        raise ValueError(f"total_laps ({effective_total_laps}) too short for min_stint_laps ({min_stint_laps}).")

    cum_deg = _build_cum_deg_table(
        circuit_key,
        max_laps=effective_total_laps,
        max_stints=3,
        fresh_tyre=True,
        neutral_stint=neutral_stint,
    )
    s1_key = int(neutral_stint) if neutral_stint is not None else 1
    s2_key = int(neutral_stint) if neutral_stint is not None else 2
    s3_key = int(neutral_stint) if neutral_stint is not None else 3
    base_race_time = baseline_pace * effective_total_laps

    candidates: list[dict[str, Any]] = []

    # 1-stop search (step = 1 lap)
    for c1, c2 in ONE_STOP_SEQUENCES:
        t1_arr = cum_deg[(s1_key, c1)]
        t2_arr = cum_deg[(s2_key, c2)]
        for pit1 in range(min_stint_laps, effective_total_laps - min_stint_laps + 1):
            l1 = pit1
            l2 = effective_total_laps - pit1
            deg_total = float(t1_arr[l1] + t2_arr[l2])
            total_time = base_race_time + deg_total + pit_loss
            candidates.append(
                {
                    "label": f"{c1[0]}-{c2[0]} (1-stop)",
                    "stops": 1,
                    "compounds": [c1, c2],
                    "pit_laps": [pit1],
                    "stints": [
                        {"stint": 1, "compound": c1, "laps": l1, "fresh_tyre": True, "start_lap": 1, "end_lap": pit1},
                        {"stint": 2, "compound": c2, "laps": l2, "fresh_tyre": True, "start_lap": pit1 + 1, "end_lap": effective_total_laps},
                    ],
                    "total_deg_sec": round(deg_total, 3),
                    "pit_loss_total_sec": round(pit_loss, 3),
                    "total_race_time_sec": round(total_time, 3),
                }
            )

    # 2-stop search (step = 2 laps for speed)
    if effective_total_laps >= 3 * min_stint_laps:
        for c1, c2, c3 in TWO_STOP_SEQUENCES:
            t1_arr = cum_deg[(s1_key, c1)]
            t2_arr = cum_deg[(s2_key, c2)]
            t3_arr = cum_deg[(s3_key, c3)]
            for pit1 in range(min_stint_laps, effective_total_laps - 2 * min_stint_laps + 1, 2):
                for pit2 in range(pit1 + min_stint_laps, effective_total_laps - min_stint_laps + 1, 2):
                    l1 = pit1
                    l2 = pit2 - pit1
                    l3 = effective_total_laps - pit2
                    deg_total = float(t1_arr[l1] + t2_arr[l2] + t3_arr[l3])
                    pit_total = 2.0 * pit_loss
                    total_time = base_race_time + deg_total + pit_total
                    candidates.append(
                        {
                            "label": f"{c1[0]}-{c2[0]}-{c3[0]} (2-stop)",
                            "stops": 2,
                            "compounds": [c1, c2, c3],
                            "pit_laps": [pit1, pit2],
                            "stints": [
                                {"stint": 1, "compound": c1, "laps": l1, "fresh_tyre": True, "start_lap": 1, "end_lap": pit1},
                                {"stint": 2, "compound": c2, "laps": l2, "fresh_tyre": True, "start_lap": pit1 + 1, "end_lap": pit2},
                                {"stint": 3, "compound": c3, "laps": l3, "fresh_tyre": True, "start_lap": pit2 + 1, "end_lap": effective_total_laps},
                            ],
                            "total_deg_sec": round(deg_total, 3),
                            "pit_loss_total_sec": round(pit_total, 3),
                            "total_race_time_sec": round(total_time, 3),
                        }
                    )

    if not candidates:
        raise ValueError("No valid strategies found for the given constraints.")

    candidates.sort(key=lambda x: x["total_race_time_sec"])
    best_time = candidates[0]["total_race_time_sec"]

    top_strategies: list[dict[str, Any]] = []
    for rank, cand in enumerate(candidates[:top_n], start=1):
        entry = dict(cand)
        entry["rank"] = rank
        entry["delta_to_best_sec"] = round(entry["total_race_time_sec"] - best_time, 3)
        top_strategies.append(entry)

    # Also find the best 1-stop and best 2-stop explicitly for UI comparison badges
    best_1stop = next((c for c in candidates if c["stops"] == 1), None)
    best_2stop = next((c for c in candidates if c["stops"] == 2), None)

    best_sim = simulate_strategy(
        circuit=circuit_key,
        stints=[
            {"compound": s["compound"], "laps": s["laps"], "fresh_tyre": s["fresh_tyre"]}
            for s in top_strategies[0]["stints"]
        ],
        total_laps=effective_total_laps,
        pit_loss_sec=pit_loss,
        neutral_stint=neutral_stint,
    )

    return {
        "circuit": circuit_key,
        "total_laps": effective_total_laps,
        "pit_loss_per_stop_sec": round(pit_loss, 3),
        "baseline_pace_sec": round(baseline_pace, 3),
        "min_stint_laps": min_stint_laps,
        "neutral_stint": neutral_stint,
        "strategies_evaluated": len(candidates),
        "best_one_stop_time_sec": best_1stop["total_race_time_sec"] if best_1stop else None,
        "best_two_stop_time_sec": best_2stop["total_race_time_sec"] if best_2stop else None,
        "optimal_strategy": top_strategies[0],
        "top_strategies": top_strategies,
        "optimal_lap_trace": best_sim["laps"],
    }

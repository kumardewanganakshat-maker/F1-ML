"""Step 3: FastAPI backend serving tire degradation curves & pit-window strategies."""

from __future__ import annotations

import sys
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Literal

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ml.optimizer import (  # noqa: E402
    find_optimal_strategies,
    get_circuits_info,
    load_artifacts,
    predict_degradation_curves,
    simulate_strategy,
)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    """Preload model & metadata artifacts once on server startup."""
    load_artifacts()
    yield


app = FastAPI(
    title="F1 Tire Degradation & Pit-Window Strategy API",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class PredictCurveRequest(BaseModel):
    circuit: str = Field(..., examples=["Bahrain"])
    stint: int = Field(1, ge=1, le=6)
    fresh_tyre: bool = True
    max_laps: int = Field(35, ge=1, le=70)


class OptimizeRequest(BaseModel):
    circuit: str = Field(..., examples=["Bahrain"])
    total_laps: int | None = Field(default=None, ge=16, le=100)
    pit_loss_sec: float | None = Field(default=None, ge=0.0, le=60.0)
    top_n: int = Field(default=5, ge=1, le=20)
    neutral_stint: int | None = Field(default=2, ge=1, le=6)


class StintInput(BaseModel):
    compound: Literal["SOFT", "MEDIUM", "HARD"]
    laps: int = Field(..., ge=1, le=100)
    fresh_tyre: bool = True


class SimulateRequest(BaseModel):
    circuit: str = Field(..., examples=["Bahrain"])
    stints: list[StintInput] = Field(..., min_length=1, max_length=6)
    total_laps: int | None = Field(default=None, ge=1, le=100)
    pit_loss_sec: float | None = Field(default=None, ge=0.0, le=60.0)
    neutral_stint: int | None = Field(default=2, ge=1, le=6)


@app.get("/health")
def health() -> dict[str, Any]:
    """Confirm trained model and baseline artifacts are loaded."""
    artifacts = load_artifacts()
    metrics = artifacts.get("metrics", {})
    return {
        "status": "ok",
        "model_loaded": artifacts["model"] is not None,
        "best_model": metrics.get("best_model", "unknown"),
        "circuits_loaded": len(artifacts["circuit_baselines"]),
        "uses_weather": artifacts["uses_weather"],
    }


@app.get("/circuits")
def circuits() -> dict[str, Any]:
    """Return supported circuits, typical race laps, baseline pace, and pit loss."""
    return {"circuits": get_circuits_info()}


@app.get("/metrics")
def metrics() -> dict[str, Any]:
    """Return model evaluation metrics and feature importances."""
    artifacts = load_artifacts()
    return {
        "metrics": artifacts["metrics"],
        "feature_importances": artifacts["feature_importances"],
    }


@app.post("/predict-curve")
def predict_curve(req: PredictCurveRequest) -> dict[str, Any]:
    """Predict deg_delta_sec curves for SOFT, MEDIUM, and HARD from TyreLife 1..max_laps."""
    try:
        return predict_degradation_curves(
            circuit=req.circuit,
            stint=req.stint,
            fresh_tyre=req.fresh_tyre,
            max_laps=req.max_laps,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/optimize")
def optimize(req: OptimizeRequest) -> dict[str, Any]:
    """Find top N fastest 1-stop / 2-stop strategies plus lap-by-lap trace of #1."""
    try:
        return find_optimal_strategies(
            circuit=req.circuit,
            total_laps=req.total_laps,
            pit_loss_sec=req.pit_loss_sec,
            top_n=req.top_n,
            neutral_stint=req.neutral_stint,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/simulate")
def simulate(req: SimulateRequest) -> dict[str, Any]:
    """Evaluate a custom user stint strategy and compare against the optimal strategy."""
    try:
        sim = simulate_strategy(
            circuit=req.circuit,
            stints=[s.model_dump() for s in req.stints],
            total_laps=req.total_laps,
            pit_loss_sec=req.pit_loss_sec,
            neutral_stint=req.neutral_stint,
        )
        optimal = find_optimal_strategies(
            circuit=req.circuit,
            total_laps=sim["total_laps"],
            pit_loss_sec=req.pit_loss_sec,
            top_n=1,
            neutral_stint=req.neutral_stint,
        )
        opt_time = optimal["optimal_strategy"]["total_race_time_sec"]
        sim["optimal_race_time_sec"] = opt_time
        sim["delta_vs_optimal_sec"] = round(sim["total_race_time_sec"] - opt_time, 3)
        sim["optimal_label"] = optimal["optimal_strategy"]["label"]
        return sim
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

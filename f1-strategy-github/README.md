# F1 Tire Degradation & Pit-Window Strategy Predictor

An end-to-end machine learning web app that learns F1 tire degradation physics from real 2024–2025 race data (OpenF1 API) using a monotonic XGBoost model, optimizes 1-stop and 2-stop pit windows, and serves live interactive race simulations through a FastAPI backend and a dark-mode React + Vite pit-wall dashboard.

## Architecture

```text
OpenF1 API (2024 & 2025 dry races)
        │
        ▼
ml/fetch_data.py ──────────► data/processed_laps.parquet (6,859 clean dry laps)
        │                    data/fastf1_cache/openf1/   (local JSON cache)
        ▼
ml/train.py ───────────────► backend/model_artifacts/
  • Leak-free weekend split    ├── best_model.joblib          (XGBoost Set B + mono)
  • Weather ablation           ├── metrics.json               (MAE / RMSE / R² + splits)
  • Monotone TyreLife (+1)     ├── feature_importances.json   (gain-normalized)
                               └── circuit_baselines.json     (pace, laps, weather)
        │
        ▼
ml/optimizer.py ◄────────── FastAPI (backend/main.py, port 8000)
  • Vectorized stint search    ├── GET  /health
  • 1-stop / 2-stop optimizer  ├── GET  /circuits
  • neutral_stint=2 default    ├── GET  /metrics
                               ├── POST /predict-curve
                               ├── POST /optimize
                               └── POST /simulate
        │
        ▼
React + Vite + Tailwind CSS + Recharts (frontend/, port 5173)
```

## Key Technical Details

### 1. Real Data Pipeline (`ml/fetch_data.py`)
- Uses the free, unauthenticated [OpenF1 API](https://api.openf1.org/v1) (`/sessions`, `/laps`, `/stints`, `/weather`, `/drivers`) with local JSON caching under `data/fastf1_cache/openf1/`.
- Covers **8 race weekends** across **2024 and 2025**: Bahrain, Spanish, British, and Italian (Monza) Grands Prix.
- Maps each lap to its `Compound`, `Stint`, `TyreLife`, and `FreshTyre` from `/stints`.
- Drops pit out-laps (`is_pit_out_lap`), pit in-laps (laps before a pit-out or end of a non-final stint), non-dry compounds, missing values, and pace outliers (`> 107%` of race median lap time).
- Merges `TrackTemp`, `AirTemp`, `Humidity`, `WindSpeed`, and `Rainfall` via `pd.merge_asof()` on UTC timestamp.
- Computes `fuel_corrected_lap_time` assuming a `0.033 s/lap` remaining fuel burn penalty.
- Output: **`6,859 rows × 21 columns`** with zero missing values.

### 2. Modeling & Leak-Free Evaluation (`ml/train.py`)
- **Strict dry filter:** `Rainfall == False` → `6,724` laps; target `deg_delta_sec` filtered to `[-0.5, 6.0]s` → `6,571` laps.
- **Target:** `deg_delta_sec = fuel_corrected_lap_time - driver_10th_pct_fuel_corrected_lap_time` computed per `(Season, Circuit, Driver)`.
- **Leak-free split:**
  - **Train (`4,703` laps, 6 races):** `2024 Bahrain`, `2024 Britain`, `2024 Italy`, `2024 Spain`, `2025 Britain`, `2025 Spain`
  - **Test (`1,868` laps, 2 races):** `2025 Bahrain`, `2025 Italy`
- **Weather ablation & monotonic regularization (`n_estimators=250`, `max_depth=3`, `min_child_weight=15`, `reg_lambda=10.0`, `learning_rate=0.03`):**

| Model | MAE (s) | RMSE (s) | R² |
|---|---:|---:|---:|
| Ridge (Set B, no weather) | 0.6580 | 0.8320 | -0.3629 |
| XGBoost (Set A, weather) | 0.6439 | 0.8251 | -0.3405 |
| **XGBoost (Set B + mono)** | **0.6462** | **0.8154** | **-0.3091** |

- **Monotonic physics verified:** With `monotone_constraints=+1` on `TyreLife`, predicted `deg_delta_sec` on `TyreLife = 1 → 30` is non-decreasing across all three compounds (`SOFT > MEDIUM > HARD`).

### 3. Honest Diagnostic Finding (Monza 2025 & `neutral_stint=2`)
- Across every race, `Stint 1` is systematically ~`0.8–1.4s` slower than `Stint 2/3` (`corr(deg_delta_sec, LapNumber)` of `-0.34` to `-0.55`). This indicates a fixed `0.033 s/lap` fuel penalty undercorrects combined real-world fuel burn + track evolution (~`0.055–0.075 s/lap`).
- In `2025 Italy` (a one-stop race with long `Stint 1`s), that residual offset pushed test `R²` negative across all models, and caused unconstrained pit optimization to rush into `Stint 2` as early as lap 8.
- `ml/optimizer.py` therefore defaults to **`neutral_stint=2`** during strategy optimization and simulation so pit windows reflect pure monotonic tyre wear (`Bahrain`: 1-stop `M-H` around L28; `Italy`: 1-stop `M-H` around L17; `Spain`: 1-stop `M-H` around L27; `Britain`: 2-stop `H-M-H` around L18/L34 vs 1-stop +0.02s). `/predict-curve` continues to expose raw model predictions per stint (`Stint 1 / 2 / 3`).

## Running Locally (Apple Silicon ARM64)

### 1. Python Environment & Data/Training Pipeline
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# (Optional — artifacts and parquet are already generated)
python ml/fetch_data.py
python ml/train.py
```

### 2. Start the FastAPI Backend (`:8000`)
```bash
.venv/bin/uvicorn backend.main:app --host 127.0.0.1 --port 8000 --reload
```
Interactive OpenAPI docs: `http://127.0.0.1:8000/docs`

### 3. Start the React + Vite Frontend (`:5173`)
```bash
cd frontend
npm install
npm run dev
```
Open `http://localhost:5173`.

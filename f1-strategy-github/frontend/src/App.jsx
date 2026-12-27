import { useEffect, useMemo, useRef, useState } from 'react'
import { Activity, AlertTriangle, Clock, Gauge, Timer, Trophy } from 'lucide-react'
import {
  getCircuits,
  getHealth,
  getMetrics,
  optimizeStrategy,
  predictCurve,
  simulateStrategy,
} from './api'
import { CompoundBadge, StintSequence } from './components/CompoundBadge'
import { DegradationChart } from './components/DegradationChart'
import { ModelTransparency } from './components/ModelTransparency'
import { PaceChart } from './components/PaceChart'
import { StrategyTable } from './components/StrategyTable'
import {
  CIRCUIT_LABELS,
  COMPOUNDS,
  COMPOUND_META,
  formatDelta,
  formatRaceTime,
} from './utils'

const MIN_STINT_LAPS = 8

function clampPitLaps(stops, totalLaps, pit1, pit2) {
  if (stops === 1) {
    const p1 = Math.max(MIN_STINT_LAPS, Math.min(totalLaps - MIN_STINT_LAPS, pit1))
    return [p1]
  }
  const p1Max = totalLaps - 2 * MIN_STINT_LAPS
  const p1 = Math.max(MIN_STINT_LAPS, Math.min(p1Max, pit1))
  const p2Min = p1 + MIN_STINT_LAPS
  const p2Max = totalLaps - MIN_STINT_LAPS
  const p2 = Math.max(p2Min, Math.min(p2Max, pit2))
  return [p1, p2]
}

export default function App() {
  const [health, setHealth] = useState(null)
  const [circuits, setCircuits] = useState([])
  const [metricsPayload, setMetricsPayload] = useState(null)
  const [selectedCircuit, setSelectedCircuit] = useState('')
  const [pitLoss, setPitLoss] = useState(22.0)
  const [curveStint, setCurveStint] = useState(2)

  const [optData, setOptData] = useState(null)
  const [curveData, setCurveData] = useState(null)
  const [simData, setSimData] = useState(null)

  const [stops, setStops] = useState(1)
  const [compounds, setCompounds] = useState(['MEDIUM', 'HARD'])
  const [pitLaps, setPitLaps] = useState([28])

  const [error, setError] = useState('')
  const [simLoading, setSimLoading] = useState(false)

  const didHydrateCircuit = useRef(false)

  // Initial bootstrap: health, circuits, model metrics
  useEffect(() => {
    let active = true
    Promise.all([getHealth(), getCircuits(), getMetrics()])
      .then(([h, c, m]) => {
        if (!active) return
        setHealth(h)
        setCircuits(c.circuits || [])
        setMetricsPayload(m)
        const initial = c.circuits?.find((x) => x.circuit === 'Bahrain') || c.circuits?.[0]
        if (initial) {
          setSelectedCircuit(initial.circuit)
          setPitLoss(initial.default_pit_loss_sec)
        }
      })
      .catch((err) => {
        if (active) setError(`Cannot reach FastAPI backend (127.0.0.1:8000): ${err.message}`)
      })
    return () => {
      active = false
    }
  }, [])

  const activeCircuitInfo = useMemo(
    () => circuits.find((c) => c.circuit === selectedCircuit) || null,
    [circuits, selectedCircuit]
  )
  const totalLaps = activeCircuitInfo?.typical_total_laps ?? 57

  // When circuit changes, reset pit loss & mark ready to hydrate simulator from #1 optimal
  const handleCircuitChange = (newCircuit) => {
    const info = circuits.find((c) => c.circuit === newCircuit)
    didHydrateCircuit.current = false
    setSelectedCircuit(newCircuit)
    if (info) setPitLoss(info.default_pit_loss_sec)
  }

  // Fetch /predict-curve when circuit or curveStint changes
  useEffect(() => {
    if (!selectedCircuit) return
    let active = true
    predictCurve({ circuit: selectedCircuit, stint: curveStint, fresh_tyre: true, max_laps: 30 })
      .then((res) => {
        if (active) setCurveData(res)
      })
      .catch((err) => {
        if (active) setError(err.message)
      })
    return () => {
      active = false
    }
  }, [selectedCircuit, curveStint])

  // Fetch /optimize when circuit or pitLoss changes (debounced)
  useEffect(() => {
    if (!selectedCircuit) return
    let active = true
    const timer = setTimeout(() => {
      optimizeStrategy({ circuit: selectedCircuit, pit_loss_sec: pitLoss, top_n: 5, neutral_stint: 2 })
        .then((res) => {
          if (!active) return
          setError('')
          setOptData(res)
          if (!didHydrateCircuit.current && res.optimal_strategy) {
            const opt = res.optimal_strategy
            setStops(opt.stops)
            setCompounds(opt.compounds)
            setPitLaps(opt.pit_laps)
            didHydrateCircuit.current = true
          }
        })
        .catch((err) => {
          if (active) setError(err.message)
        })
    }, 150)
    return () => {
      active = false
      clearTimeout(timer)
    }
  }, [selectedCircuit, pitLoss])

  // Build valid stint list for current simulator state
  const customStints = useMemo(() => {
    const clamped = clampPitLaps(stops, totalLaps, pitLaps[0] ?? Math.round(totalLaps / 2), pitLaps[1] ?? Math.round((totalLaps * 2) / 3))
    if (stops === 1) {
      return [
        { compound: compounds[0] || 'MEDIUM', laps: clamped[0], fresh_tyre: true },
        { compound: compounds[1] || 'HARD', laps: totalLaps - clamped[0], fresh_tyre: true },
      ]
    }
    return [
      { compound: compounds[0] || 'SOFT', laps: clamped[0], fresh_tyre: true },
      { compound: compounds[1] || 'MEDIUM', laps: clamped[1] - clamped[0], fresh_tyre: true },
      { compound: compounds[2] || 'HARD', laps: totalLaps - clamped[1], fresh_tyre: true },
    ]
  }, [stops, totalLaps, pitLaps, compounds])

  // Debounced live simulation via POST /simulate
  useEffect(() => {
    if (!selectedCircuit || !activeCircuitInfo) return
    const controller = new AbortController()
    const timer = setTimeout(() => {
      setSimLoading(true)
      simulateStrategy(
        {
          circuit: selectedCircuit,
          stints: customStints,
          total_laps: totalLaps,
          pit_loss_sec: pitLoss,
          neutral_stint: 2,
        },
        controller.signal
      )
        .then((res) => {
          setError('')
          setSimData(res)
        })
        .catch((err) => {
          if (err.name !== 'AbortError') setError(err.message)
        })
        .finally(() => {
          if (!controller.signal.aborted) setSimLoading(false)
        })
    }, 120)
    return () => {
      clearTimeout(timer)
      controller.abort()
    }
  }, [selectedCircuit, activeCircuitInfo, customStints, totalLaps, pitLoss])

  const handleStopsToggle = (newStops) => {
    if (newStops === stops) return
    setStops(newStops)
    if (newStops === 1) {
      const p1 = Math.max(MIN_STINT_LAPS, Math.min(totalLaps - MIN_STINT_LAPS, Math.round(totalLaps * 0.48)))
      setCompounds([compounds[0] || 'MEDIUM', compounds[compounds.length - 1] || 'HARD'])
      setPitLaps([p1])
    } else {
      const p1 = Math.max(MIN_STINT_LAPS, Math.round(totalLaps * 0.32))
      const p2 = Math.min(totalLaps - MIN_STINT_LAPS, Math.max(p1 + MIN_STINT_LAPS, Math.round(totalLaps * 0.65)))
      setCompounds(['SOFT', 'MEDIUM', 'HARD'])
      setPitLaps([p1, p2])
    }
  }

  const handleCompoundChange = (idx, value) => {
    setCompounds((prev) => prev.map((c, i) => (i === idx ? value : c)))
  }

  const handlePitSlider = (idx, rawValue) => {
    const val = Number(rawValue)
    if (stops === 1) {
      setPitLaps(clampPitLaps(1, totalLaps, val))
    } else {
      const cur1 = pitLaps[0] ?? Math.round(totalLaps * 0.32)
      const cur2 = pitLaps[1] ?? Math.round(totalLaps * 0.65)
      if (idx === 0) {
        const next1 = Math.min(val, cur2 - MIN_STINT_LAPS)
        setPitLaps(clampPitLaps(2, totalLaps, next1, cur2))
      } else {
        const next2 = Math.max(val, cur1 + MIN_STINT_LAPS)
        setPitLaps(clampPitLaps(2, totalLaps, cur1, next2))
      }
    }
  }

  const handleLoadStrategy = (strategy) => {
    setStops(strategy.stops)
    setCompounds([...strategy.compounds])
    setPitLaps([...strategy.pit_laps])
  }

  const opt = optData?.optimal_strategy
  const activeSignature = `${compounds.join('-')}:${clampPitLaps(stops, totalLaps, pitLaps[0] ?? 18, pitLaps[1] ?? 36).join(',')}`
  const deltaVsOpt = simData?.delta_vs_optimal_sec ?? 0
  const isNearOptimal = Math.abs(deltaVsOpt) <= 0.1

  const oneVsTwoGap = useMemo(() => {
    if (!optData?.best_one_stop_time_sec || !optData?.best_two_stop_time_sec) return null
    const diff = optData.best_two_stop_time_sec - optData.best_one_stop_time_sec
    return {
      diff,
      faster: diff > 0 ? '1-Stop' : '2-Stop',
      absGap: Math.abs(diff),
    }
  }, [optData])

  const clampedDisplayPits = clampPitLaps(stops, totalLaps, pitLaps[0] ?? 18, pitLaps[1] ?? 36)

  return (
    <div className="min-h-screen bg-[#0b0f14] text-slate-100">
      <div className="mx-auto max-w-[1440px] px-4 py-5 sm:px-6 lg:px-8">
        {/* 1. Top Control Bar */}
        <header className="mb-5 flex flex-col gap-4 rounded-xl border border-[#1e293b] bg-[#111820] px-5 py-4 lg:flex-row lg:items-center lg:justify-between">
          <div className="flex items-center gap-3">
            <div className="flex h-9 w-9 items-center justify-center rounded-lg border border-red-500/30 bg-red-500/15">
              <Gauge className="h-5 w-5 text-red-400" />
            </div>
            <div>
              <h1 className="text-base font-semibold tracking-tight text-slate-100">
                F1 Tire Degradation &amp; Pit-Window Strategy
              </h1>
              <p className="text-xs text-slate-400">
                OpenF1 2024–2025 race telemetry · Monotonic XGBoost pit-wall simulator
              </p>
            </div>
          </div>

          <div className="flex flex-wrap items-center gap-4">
            {/* Circuit Selector */}
            <div className="flex items-center gap-2">
              <label htmlFor="circuit-select" className="text-[11px] font-medium uppercase tracking-wider text-slate-400">
                Circuit
              </label>
              <select
                id="circuit-select"
                value={selectedCircuit}
                onChange={(e) => handleCircuitChange(e.target.value)}
                className="rounded-lg border border-[#1e293b] bg-[#0b0f14] px-3 py-1.5 text-xs font-medium text-slate-100 outline-none transition focus:border-sky-500 focus:ring-1 focus:ring-sky-500/40"
              >
                {circuits.map((c) => (
                  <option key={c.circuit} value={c.circuit}>
                    {CIRCUIT_LABELS[c.circuit] || c.circuit} ({c.typical_total_laps}L)
                  </option>
                ))}
              </select>
            </div>

            {/* Pit-lane Loss Slider */}
            <div className="flex items-center gap-3 rounded-lg border border-[#1e293b] bg-[#0b0f14] px-3 py-1.5">
              <label htmlFor="pit-loss-slider" className="text-[11px] font-medium uppercase tracking-wider text-slate-400">
                Pit Loss
              </label>
              <input
                id="pit-loss-slider"
                type="range"
                min="16"
                max="30"
                step="0.5"
                value={pitLoss}
                onChange={(e) => setPitLoss(Number(e.target.value))}
                className="pit-slider w-24 sm:w-28"
              />
              <span className="w-11 text-right font-mono-num text-xs font-semibold text-sky-400">
                {pitLoss.toFixed(1)}s
              </span>
            </div>

            {/* Live Health Badge */}
            <div
              className={`inline-flex items-center gap-2 rounded-full border px-3 py-1 text-[11px] font-medium ${
                health?.model_loaded
                  ? 'border-emerald-500/30 bg-emerald-500/10 text-emerald-400'
                  : 'border-amber-500/30 bg-amber-500/10 text-amber-400'
              }`}
            >
              <span
                className={`h-2 w-2 rounded-full ${
                  health?.model_loaded ? 'bg-emerald-400 shadow-[0_0_8px_#34d399]' : 'bg-amber-400'
                }`}
              />
              {health?.model_loaded ? 'Model Loaded' : 'Connecting…'}
            </div>
          </div>
        </header>

        {error && (
          <div className="mb-4 flex items-center gap-2 rounded-lg border border-red-500/30 bg-red-500/10 px-4 py-2.5 text-xs text-red-300">
            <AlertTriangle className="h-4 w-4 shrink-0" />
            <span>{error}</span>
          </div>
        )}

        {/* 2. KPI Summary Row */}
        <section className="mb-5 grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-4">
          {/* #1 Optimal Strategy */}
          <div className="rounded-xl border border-[#1e293b] bg-[#111820] p-4">
            <div className="flex items-center justify-between text-[11px] font-medium uppercase tracking-wider text-slate-400">
              <span>#1 Optimal Strategy</span>
              <Trophy className="h-4 w-4 text-sky-400" />
            </div>
            <div className="mt-2.5 flex flex-wrap items-center gap-2.5">
              {opt ? <StintSequence compounds={opt.compounds} size="md" /> : <span className="text-slate-500">—</span>}
              {opt && (
                <span className="rounded-md bg-sky-500/15 px-2 py-0.5 font-mono-num text-[11px] font-semibold text-sky-300">
                  {opt.stops}-Stop
                </span>
              )}
            </div>
            <div className="mt-2 font-mono-num text-xs text-slate-400">
              Pit lap{opt?.pit_laps?.length > 1 ? 's' : ''}:{' '}
              <span className="text-slate-200">{opt ? opt.pit_laps.map((l) => `L${l}`).join(' · ') : '—'}</span>
            </div>
          </div>

          {/* Predicted Race Time */}
          <div className="rounded-xl border border-[#1e293b] bg-[#111820] p-4">
            <div className="flex items-center justify-between text-[11px] font-medium uppercase tracking-wider text-slate-400">
              <span>Predicted Race Time</span>
              <Clock className="h-4 w-4 text-slate-400" />
            </div>
            <div className="mt-2 font-mono-num text-2xl font-semibold tracking-tight text-slate-100">
              {opt ? formatRaceTime(opt.total_race_time_sec) : '—'}
            </div>
            <div className="mt-1 font-mono-num text-xs text-slate-400">
              {opt ? `${opt.total_race_time_sec.toFixed(2)}s · ${optData.total_laps} laps` : '—'}
            </div>
          </div>

          {/* Custom Time vs Optimal */}
          <div className="rounded-xl border border-[#1e293b] bg-[#111820] p-4">
            <div className="flex items-center justify-between text-[11px] font-medium uppercase tracking-wider text-slate-400">
              <span>Your Custom Time</span>
              <Timer className="h-4 w-4 text-emerald-400" />
            </div>
            <div className="mt-2 flex items-baseline justify-between gap-2">
              <span className="font-mono-num text-2xl font-semibold tracking-tight text-slate-100">
                {simData ? formatRaceTime(simData.total_race_time_sec) : '—'}
              </span>
              {simData && (
                <span
                  className={`rounded-md border px-2 py-0.5 font-mono-num text-xs font-semibold ${
                    isNearOptimal
                      ? 'border-emerald-500/40 bg-emerald-500/15 text-emerald-400'
                      : 'border-red-500/40 bg-red-500/15 text-red-400'
                  }`}
                >
                  Δ {formatDelta(deltaVsOpt)}
                </span>
              )}
            </div>
            <div className="mt-1 font-mono-num text-xs text-slate-400">
              {simLoading ? 'Simulating…' : simData ? `Deg +${simData.total_deg_sec.toFixed(1)}s · Pit +${simData.pit_loss_total_sec.toFixed(1)}s` : '—'}
            </div>
          </div>

          {/* 1-Stop vs 2-Stop Gap */}
          <div className="rounded-xl border border-[#1e293b] bg-[#111820] p-4">
            <div className="flex items-center justify-between text-[11px] font-medium uppercase tracking-wider text-slate-400">
              <span>1-Stop vs 2-Stop Gap</span>
              <Activity className="h-4 w-4 text-amber-400" />
            </div>
            <div className="mt-2 font-mono-num text-2xl font-semibold tracking-tight text-slate-100">
              {oneVsTwoGap ? `${oneVsTwoGap.absGap.toFixed(2)}s` : '—'}
            </div>
            <div className="mt-1 text-xs text-slate-400">
              {oneVsTwoGap ? (
                <>
                  <span className="font-semibold text-amber-300">{oneVsTwoGap.faster}</span> faster at{' '}
                  <span className="font-mono-num text-slate-300">{pitLoss.toFixed(1)}s</span> pit loss
                </>
              ) : (
                '—'
              )}
            </div>
          </div>
        </section>

        {/* 3. Main Interactive Workspace */}
        <section className="mb-5 grid grid-cols-1 gap-5 lg:grid-cols-12">
          {/* Left — Custom Strategy Simulator */}
          <div className="flex flex-col rounded-xl border border-[#1e293b] bg-[#111820] p-5 lg:col-span-7 min-w-0">
            <div className="mb-4 flex flex-wrap items-center justify-between gap-3">
              <div>
                <h2 className="text-sm font-semibold tracking-wide text-slate-100">Custom Strategy Simulator</h2>
                <p className="mt-0.5 text-xs text-slate-400">
                  Adjust pit stops, compounds &amp; pit laps to compare live against the #1 optimal strategy
                </p>
              </div>
              <div className="inline-flex rounded-lg border border-[#1e293b] bg-[#0b0f14] p-0.5">
                {[1, 2].map((n) => (
                  <button
                    key={n}
                    type="button"
                    onClick={() => handleStopsToggle(n)}
                    className={`rounded-md px-3 py-1 text-xs font-medium transition ${
                      stops === n
                        ? 'bg-sky-500/20 text-sky-300 shadow-sm ring-1 ring-sky-500/40'
                        : 'text-slate-400 hover:text-slate-200'
                    }`}
                  >
                    {n}-Stop
                  </button>
                ))}
              </div>
            </div>

            {/* Compound Selectors + Stint Strip */}
            <div className="mb-4 grid grid-cols-1 gap-3 sm:grid-cols-3">
              {customStints.map((st, idx) => (
                <div
                  key={idx}
                  className="rounded-lg border border-[#1e293b] bg-[#0b0f14]/80 px-3 py-2.5"
                >
                  <div className="mb-2 flex items-center justify-between">
                    <span className="text-[11px] font-medium uppercase tracking-wider text-slate-400">
                      Stint {idx + 1}
                    </span>
                    <span className="font-mono-num text-[11px] text-slate-300">{st.laps} laps</span>
                  </div>
                  <div className="flex items-center gap-1.5">
                    {COMPOUNDS.map((comp) => {
                      const active = st.compound === comp
                      const meta = COMPOUND_META[comp]
                      return (
                        <button
                          key={comp}
                          type="button"
                          onClick={() => handleCompoundChange(idx, comp)}
                          className={`flex-1 rounded-md border px-2 py-1 text-[11px] font-semibold transition ${
                            active
                              ? `${meta.bg} ${meta.border} ${meta.text}`
                              : 'border-[#1e293b] bg-transparent text-slate-500 hover:border-slate-600 hover:text-slate-300'
                          }`}
                        >
                          {meta.code}
                        </button>
                      )
                    })}
                  </div>
                </div>
              ))}
            </div>

            {/* Pit-Lap Slider(s) */}
            <div className="mb-4 space-y-2.5 rounded-lg border border-[#1e293b] bg-[#0b0f14]/60 px-4 py-3">
              {clampedDisplayPits.map((lap, idx) => {
                const minLap = idx === 0 ? MIN_STINT_LAPS : clampedDisplayPits[0] + MIN_STINT_LAPS
                const maxLap =
                  idx === clampedDisplayPits.length - 1
                    ? totalLaps - MIN_STINT_LAPS
                    : clampedDisplayPits[1] - MIN_STINT_LAPS
                return (
                  <div key={`pit-slider-${idx}`} className="flex items-center gap-3">
                    <label
                      htmlFor={`pit-lap-${idx}`}
                      className="flex w-20 shrink-0 items-center gap-1.5 text-xs font-medium text-slate-300"
                    >
                      <CompoundBadge compound={customStints[idx]?.compound} size="xs" />
                      <span>Pit {idx + 1}</span>
                    </label>
                    <input
                      id={`pit-lap-${idx}`}
                      type="range"
                      min={minLap}
                      max={Math.max(minLap, maxLap)}
                      step={1}
                      value={lap}
                      onChange={(e) => handlePitSlider(idx, e.target.value)}
                      className="pit-slider flex-1"
                    />
                    <span className="w-16 text-right font-mono-num text-xs font-semibold text-emerald-400">
                      Lap {lap}
                    </span>
                  </div>
                )
              })}
            </div>

            {/* Visual Stint Timeline Bar */}
            <div className="mb-3 flex h-3 w-full overflow-hidden rounded-full bg-[#0b0f14]">
              {customStints.map((st, idx) => {
                const pct = (st.laps / totalLaps) * 100
                return (
                  <div
                    key={`bar-${idx}`}
                    style={{
                      width: `${pct}%`,
                      backgroundColor: COMPOUND_META[st.compound]?.color,
                    }}
                    title={`Stint ${idx + 1}: ${st.compound} (${st.laps} laps)`}
                    className="h-full border-r-2 border-[#0b0f14] last:border-r-0 transition-all duration-150"
                  />
                )
              })}
            </div>

            <PaceChart
              optimalTrace={optData?.optimal_lap_trace}
              customTrace={simData?.laps}
              optimalPits={opt?.pit_laps}
              customPits={simData?.pit_laps}
            />
          </div>

          {/* Right — Tyre Degradation Curve */}
          <div className="lg:col-span-5 min-w-0">
            <DegradationChart
              curveData={curveData}
              selectedStint={curveStint}
              onStintChange={setCurveStint}
            />
          </div>
        </section>

        {/* 4. Bottom Row */}
        <section className="grid grid-cols-1 gap-5 lg:grid-cols-12">
          <div className="lg:col-span-7 min-w-0">
            <StrategyTable
              strategies={optData?.top_strategies}
              strategiesEvaluated={optData?.strategies_evaluated ?? 0}
              activeSignature={activeSignature}
              onSelectStrategy={handleLoadStrategy}
            />
          </div>
          <div className="lg:col-span-5 min-w-0">
            <ModelTransparency metricsPayload={metricsPayload} />
          </div>
        </section>
      </div>
    </div>
  )
}

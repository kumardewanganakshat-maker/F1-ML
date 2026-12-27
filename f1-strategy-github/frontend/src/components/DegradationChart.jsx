import {
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts'
import { COMPOUND_META } from '../utils'

function DegTooltip({ active, payload, label }) {
  if (!active || !payload?.length) return null
  return (
    <div className="rounded-lg border border-slate-700 bg-[#0b0f14]/95 px-3 py-2 text-xs shadow-xl backdrop-blur">
      <div className="mb-1.5 font-mono-num font-semibold text-slate-200">Tyre Life: {label} laps</div>
      {payload.map((entry) => (
        <div key={entry.dataKey} className="flex items-center justify-between gap-4 py-0.5">
          <span className="inline-flex items-center gap-1.5" style={{ color: entry.color }}>
            <span className="h-2 w-2 rounded-full" style={{ backgroundColor: entry.color }} />
            {entry.name}
          </span>
          <span className="font-mono-num text-slate-100">+{Number(entry.value).toFixed(3)}s</span>
        </div>
      ))}
    </div>
  )
}

export function DegradationChart({ curveData, selectedStint, onStintChange }) {
  const points = curveData?.points ?? []

  return (
    <div className="flex h-full flex-col rounded-xl border border-[#1e293b] bg-[#111820] p-5">
      <div className="mb-4 flex flex-wrap items-start justify-between gap-3">
        <div>
          <h2 className="text-sm font-semibold tracking-wide text-slate-100">Tyre Degradation Curve</h2>
          <p className="mt-0.5 text-xs text-slate-400">
            Predicted <span className="font-mono-num text-slate-300">deg_delta_sec</span> · Fresh tyres (TyreLife 1 → 30)
          </p>
        </div>
        <div className="inline-flex rounded-lg border border-[#1e293b] bg-[#0b0f14] p-0.5">
          {[1, 2, 3].map((stint) => (
            <button
              key={stint}
              type="button"
              onClick={() => onStintChange(stint)}
              className={`rounded-md px-2.5 py-1 text-[11px] font-medium transition ${
                selectedStint === stint
                  ? 'bg-slate-800 text-slate-100 shadow-sm'
                  : 'text-slate-400 hover:text-slate-200'
              }`}
            >
              Stint {stint}
            </button>
          ))}
        </div>
      </div>

      {!points.length ? (
        <div className="flex h-[320px] items-center justify-center rounded-lg border border-dashed border-[#1e293b] text-xs text-slate-500">
          Loading degradation curves…
        </div>
      ) : (
        <div className="h-[320px] w-full min-w-0 flex-1">
          <ResponsiveContainer width="100%" height="100%">
            <LineChart data={points} margin={{ top: 10, right: 16, left: 0, bottom: 4 }}>
              <CartesianGrid stroke="#1e293b" strokeDasharray="3 3" vertical={false} />
              <XAxis
                dataKey="tyre_life"
                stroke="#64748b"
                tick={{ fontSize: 11, fill: '#94a3b8' }}
                tickLine={false}
                axisLine={{ stroke: '#1e293b' }}
                label={{ value: 'Tyre Life (laps)', position: 'insideBottomRight', offset: -2, fill: '#64748b', fontSize: 11 }}
              />
              <YAxis
                stroke="#64748b"
                tick={{ fontSize: 11, fill: '#94a3b8' }}
                tickLine={false}
                axisLine={false}
                width={48}
                tickFormatter={(v) => `+${v.toFixed(1)}s`}
              />
              <Tooltip content={<DegTooltip />} />
              <Legend
                wrapperStyle={{ fontSize: '11px', paddingTop: '8px' }}
                formatter={(value) => <span className="text-slate-300">{value}</span>}
              />
              <Line
                type="monotone"
                dataKey="SOFT"
                name="SOFT"
                stroke={COMPOUND_META.SOFT.color}
                strokeWidth={2.25}
                dot={false}
                isAnimationActive={false}
              />
              <Line
                type="monotone"
                dataKey="MEDIUM"
                name="MEDIUM"
                stroke={COMPOUND_META.MEDIUM.color}
                strokeWidth={2.25}
                dot={false}
                isAnimationActive={false}
              />
              <Line
                type="monotone"
                dataKey="HARD"
                name="HARD"
                stroke={COMPOUND_META.HARD.color}
                strokeWidth={2.25}
                dot={false}
                isAnimationActive={false}
              />
            </LineChart>
          </ResponsiveContainer>
        </div>
      )}

      {points.length > 0 && (
        <div className="mt-4 grid grid-cols-3 gap-2 border-t border-[#1e293b] pt-3">
          {['SOFT', 'MEDIUM', 'HARD'].map((comp) => {
            const first = points[0][comp]
            const last = points[points.length - 1][comp]
            const meta = COMPOUND_META[comp]
            return (
              <div key={comp} className="rounded-lg bg-[#0b0f14]/80 px-3 py-2">
                <div className="flex items-center gap-1.5 text-[11px] font-medium" style={{ color: meta.color }}>
                  <span className="h-2 w-2 rounded-full" style={{ backgroundColor: meta.color }} />
                  {comp}
                </div>
                <div className="mt-1 font-mono-num text-xs text-slate-200">
                  +{first.toFixed(2)}s → +{last.toFixed(2)}s
                </div>
                <div className="font-mono-num text-[10px] text-slate-500">
                  Δ +{(last - first).toFixed(2)}s over 30L
                </div>
              </div>
            )
          })}
        </div>
      )}
    </div>
  )
}

import {
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts'
import { COMPOUND_META, formatLapTime } from '../utils'

function CustomTooltip({ active, payload, label }) {
  if (!active || !payload?.length) return null
  const row = payload[0].payload
  return (
    <div className="rounded-lg border border-slate-700 bg-[#0b0f14]/95 px-3 py-2 text-xs shadow-xl backdrop-blur">
      <div className="mb-1.5 font-mono-num font-semibold text-slate-200">Lap {label}</div>
      {row.optTime != null && (
        <div className="flex items-center justify-between gap-4 py-0.5">
          <span className="inline-flex items-center gap-1.5 text-sky-400">
            <span className="h-2 w-2 rounded-full bg-sky-400" />
            Optimal ({COMPOUND_META[row.optCompound]?.code ?? '?'} · L{row.optLife})
          </span>
          <span className="font-mono-num text-slate-100">{formatLapTime(row.optTime)}</span>
        </div>
      )}
      {row.customTime != null && (
        <div className="flex items-center justify-between gap-4 py-0.5">
          <span className="inline-flex items-center gap-1.5 text-emerald-400">
            <span className="h-2 w-2 rounded-full bg-emerald-400" />
            Custom ({COMPOUND_META[row.customCompound]?.code ?? '?'} · L{row.customLife})
          </span>
          <span className="font-mono-num text-slate-100">{formatLapTime(row.customTime)}</span>
        </div>
      )}
    </div>
  )
}

export function PaceChart({ optimalTrace = [], customTrace = [], optimalPits = [], customPits = [] }) {
  const byLap = new Map()

  for (const l of optimalTrace) {
    byLap.set(l.lap, {
      lap: l.lap,
      optTime: l.pred_lap_time_sec,
      optCompound: l.compound,
      optLife: l.tyre_life,
    })
  }
  for (const l of customTrace) {
    const existing = byLap.get(l.lap) || { lap: l.lap }
    existing.customTime = l.pred_lap_time_sec
    existing.customCompound = l.compound
    existing.customLife = l.tyre_life
    byLap.set(l.lap, existing)
  }

  const data = Array.from(byLap.values()).sort((a, b) => a.lap - b.lap)

  if (!data.length) {
    return (
      <div className="flex h-[270px] items-center justify-center rounded-lg border border-dashed border-[#1e293b] text-xs text-slate-500">
        Loading lap-by-lap telemetry…
      </div>
    )
  }

  const values = data.flatMap((d) => [d.optTime, d.customTime]).filter((v) => v != null)
  const minY = Math.floor((Math.min(...values) - 0.25) * 10) / 10
  const maxY = Math.ceil((Math.max(...values) + 0.25) * 10) / 10

  return (
    <div className="h-[270px] w-full min-w-0">
      <ResponsiveContainer width="100%" height="100%">
        <LineChart data={data} margin={{ top: 14, right: 16, left: 4, bottom: 4 }}>
          <CartesianGrid stroke="#1e293b" strokeDasharray="3 3" vertical={false} />
          <XAxis
            dataKey="lap"
            stroke="#64748b"
            tick={{ fontSize: 11, fill: '#94a3b8' }}
            tickLine={false}
            axisLine={{ stroke: '#1e293b' }}
            label={{ value: 'Lap', position: 'insideBottomRight', offset: -2, fill: '#64748b', fontSize: 11 }}
          />
          <YAxis
            domain={[minY, maxY]}
            stroke="#64748b"
            tick={{ fontSize: 11, fill: '#94a3b8' }}
            tickLine={false}
            axisLine={false}
            width={52}
            tickFormatter={(v) => `${v.toFixed(1)}s`}
          />
          <Tooltip content={<CustomTooltip />} />
          <Legend
            wrapperStyle={{ fontSize: '11px', paddingTop: '6px' }}
            formatter={(value) => <span className="text-slate-300">{value}</span>}
          />
          {optimalPits.map((lap, idx) => (
            <ReferenceLine
              key={`opt-pit-${lap}`}
              x={lap}
              stroke="#38bdf8"
              strokeDasharray="4 4"
              strokeOpacity={0.55}
              label={{ value: `OPT P${idx + 1}`, position: 'top', fill: '#38bdf8', fontSize: 9 }}
            />
          ))}
          {customPits.map((lap, idx) => (
            <ReferenceLine
              key={`cust-pit-${lap}`}
              x={lap}
              stroke="#10b981"
              strokeDasharray="2 3"
              strokeOpacity={0.75}
              label={{ value: `P${idx + 1} L${lap}`, position: 'insideTopRight', fill: '#34d399', fontSize: 9 }}
            />
          ))}
          <Line
            type="monotone"
            dataKey="optTime"
            name="Optimal Strategy"
            stroke="#38bdf8"
            strokeWidth={2}
            strokeDasharray="5 4"
            dot={false}
            isAnimationActive={false}
          />
          <Line
            type="monotone"
            dataKey="customTime"
            name="Your Custom Strategy"
            stroke="#10b981"
            strokeWidth={2.25}
            dot={false}
            isAnimationActive={false}
          />
        </LineChart>
      </ResponsiveContainer>
    </div>
  )
}

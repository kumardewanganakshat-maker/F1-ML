import {
  Bar,
  BarChart,
  Cell,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts'
import { Info } from 'lucide-react'
import { COMPOUND_META } from '../utils'

function ImpTooltip({ active, payload }) {
  if (!active || !payload?.length) return null
  const item = payload[0].payload
  return (
    <div className="rounded-lg border border-slate-700 bg-[#0b0f14]/95 px-2.5 py-1.5 text-xs shadow-xl">
      <div className="font-mono-num font-medium text-slate-200">{item.feature}</div>
      <div className="font-mono-num text-sky-400">{(item.importance * 100).toFixed(1)}% gain</div>
    </div>
  )
}

export function ModelTransparency({ metricsPayload }) {
  const metrics = metricsPayload?.metrics
  const importances = (metricsPayload?.feature_importances ?? []).slice(0, 7)

  if (!metrics) {
    return (
      <div className="flex items-center justify-center rounded-xl border border-[#1e293b] bg-[#111820] p-5 text-xs text-slate-500">
        Loading model metrics…
      </div>
    )
  }

  const bestModel = metrics.best_model
  const modelEntries = Object.entries(metrics.models ?? {})
  const bestStats = metrics.models?.[bestModel]
  const compRows = ['SOFT', 'MEDIUM', 'HARD']
    .map((c) => ({ compound: c, ...(bestStats?.by_compound?.[c] || {}) }))
    .filter((r) => r.count != null)

  return (
    <div className="flex flex-col rounded-xl border border-[#1e293b] bg-[#111820] p-5">
      <div className="mb-4 flex items-start justify-between gap-2">
        <div>
          <h2 className="text-sm font-semibold tracking-wide text-slate-100">Model Transparency</h2>
          <p className="mt-0.5 text-xs text-slate-400">
            Held-out 2025 Bahrain &amp; Italy ({metrics.split?.test_rows?.toLocaleString()} test laps)
          </p>
        </div>
        <span className="shrink-0 rounded-md border border-sky-500/30 bg-sky-500/10 px-2 py-0.5 font-mono-num text-[10px] font-medium text-sky-300">
          Monotonic +1
        </span>
      </div>

      <div className="overflow-x-auto">
        <table className="w-full border-collapse text-left text-xs">
          <thead>
            <tr className="border-b border-[#1e293b] text-[10px] font-semibold uppercase tracking-wider text-slate-500">
              <th className="py-1.5 pr-2">Model</th>
              <th className="py-1.5 px-2 text-right">MAE (s)</th>
              <th className="py-1.5 px-2 text-right">RMSE (s)</th>
              <th className="py-1.5 pl-2 text-right">R²</th>
            </tr>
          </thead>
          <tbody className="divide-y divide-[#1e293b]/70">
            {modelEntries.map(([name, res]) => {
              const isBest = name === bestModel
              return (
                <tr key={name} className={isBest ? 'bg-sky-500/8' : ''}>
                  <td className="py-2 pr-2 font-medium text-slate-200">
                    {name}
                    {isBest && (
                      <span className="ml-1.5 rounded bg-emerald-500/15 px-1 py-0.5 text-[9px] font-semibold uppercase text-emerald-400">
                        Active
                      </span>
                    )}
                  </td>
                  <td className="py-2 px-2 text-right font-mono-num text-slate-200">{res.overall.mae.toFixed(4)}</td>
                  <td className="py-2 px-2 text-right font-mono-num font-semibold text-slate-100">
                    {res.overall.rmse.toFixed(4)}
                  </td>
                  <td className="py-2 pl-2 text-right font-mono-num text-slate-400">{res.overall.r2.toFixed(4)}</td>
                </tr>
              )
            })}
          </tbody>
        </table>
      </div>

      <div className="mt-4 grid grid-cols-1 gap-4 sm:grid-cols-5">
        <div className="sm:col-span-3 min-w-0">
          <div className="mb-1.5 text-[10px] font-semibold uppercase tracking-wider text-slate-500">
            Top Feature Importances (Gain)
          </div>
          <div className="h-[155px] w-full">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={importances} layout="vertical" margin={{ top: 0, right: 12, left: 0, bottom: 0 }}>
                <XAxis type="number" hide domain={[0, 'dataMax']} />
                <YAxis
                  type="category"
                  dataKey="feature"
                  width={98}
                  tick={{ fontSize: 10, fill: '#94a3b8' }}
                  tickLine={false}
                  axisLine={false}
                />
                <Tooltip content={<ImpTooltip />} cursor={{ fill: '#1e293b', fillOpacity: 0.4 }} />
                <Bar dataKey="importance" radius={[0, 4, 4, 0]} isAnimationActive={false}>
                  {importances.map((entry, idx) => (
                    <Cell
                      key={entry.feature}
                      fill={entry.feature === 'TyreLife' ? '#10b981' : idx === 0 ? '#38bdf8' : '#475569'}
                    />
                  ))}
                </Bar>
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>

        <div className="sm:col-span-2">
          <div className="mb-1.5 text-[10px] font-semibold uppercase tracking-wider text-slate-500">
            Active Model MAE by Compound
          </div>
          <div className="space-y-2">
            {compRows.map((row) => {
              const meta = COMPOUND_META[row.compound]
              return (
                <div
                  key={row.compound}
                  className="flex items-center justify-between rounded-lg bg-[#0b0f14]/80 px-2.5 py-2 text-xs"
                >
                  <span className="inline-flex items-center gap-1.5 font-medium" style={{ color: meta.color }}>
                    <span className="h-2 w-2 rounded-full" style={{ backgroundColor: meta.color }} />
                    {row.compound}
                    <span className="font-mono-num text-[10px] text-slate-500">({row.count})</span>
                  </span>
                  <span className="font-mono-num text-slate-100">{row.mae.toFixed(3)}s</span>
                </div>
              )
            })}
          </div>
        </div>
      </div>

      <div className="mt-4 flex gap-2 rounded-lg border border-amber-500/20 bg-amber-500/5 px-3 py-2 text-[11px] leading-relaxed text-slate-400">
        <Info className="mt-0.5 h-3.5 w-3.5 shrink-0 text-amber-400" />
        <span>
          <strong className="text-slate-300">Honest note:</strong> A fixed{' '}
          <span className="font-mono-num text-slate-300">0.033 s/lap</span> fuel penalty slightly undercorrects
          combined fuel burn + track evolution, so later stints appear faster than Stint 1 (pushing Monza 2025 R²
          negative). The optimizer holds <span className="font-mono-num text-slate-300">Stint = 2</span> neutral so
          pit windows reflect pure monotonic tyre wear.
        </span>
      </div>
    </div>
  )
}

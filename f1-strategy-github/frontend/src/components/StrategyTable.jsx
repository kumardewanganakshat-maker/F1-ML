import { StintSequence } from './CompoundBadge'
import { formatDelta, formatTotalMinutes } from '../utils'

export function StrategyTable({ strategies = [], strategiesEvaluated = 0, activeSignature, onSelectStrategy }) {
  const sigOf = (s) => `${s.compounds.join('-')}:${s.pit_laps.join(',')}`

  return (
    <div className="flex flex-col rounded-xl border border-[#1e293b] bg-[#111820] p-5">
      <div className="mb-4 flex items-start justify-between gap-3">
        <div>
          <h2 className="text-sm font-semibold tracking-wide text-slate-100">Top 5 Ranked Strategies</h2>
          <p className="mt-0.5 text-xs text-slate-400">
            Click any row to load into the custom simulator ·{' '}
            <span className="font-mono-num text-slate-300">{strategiesEvaluated.toLocaleString()}</span> evaluated
          </p>
        </div>
      </div>

      <div className="overflow-x-auto">
        <table className="w-full min-w-[540px] border-collapse text-left text-xs">
          <thead>
            <tr className="border-b border-[#1e293b] text-[10px] font-semibold uppercase tracking-wider text-slate-500">
              <th className="py-2 pr-2">#</th>
              <th className="py-2 px-2">Strategy</th>
              <th className="py-2 px-2 text-center">Stops</th>
              <th className="py-2 px-2">Pit Laps</th>
              <th className="py-2 px-2 text-right">Total Time</th>
              <th className="py-2 px-2 text-right">Deg Lost</th>
              <th className="py-2 px-2 text-right">Pit Loss</th>
              <th className="py-2 pl-2 text-right">Δ vs #1</th>
            </tr>
          </thead>
          <tbody className="divide-y divide-[#1e293b]/70">
            {strategies.map((s) => {
              const isSelected = activeSignature === sigOf(s)
              return (
                <tr
                  key={`${s.rank}-${sigOf(s)}`}
                  role="button"
                  tabIndex={0}
                  onClick={() => onSelectStrategy(s)}
                  onKeyDown={(e) => {
                    if (e.key === 'Enter' || e.key === ' ') {
                      e.preventDefault()
                      onSelectStrategy(s)
                    }
                  }}
                  className={`cursor-pointer transition focus-visible:outline focus-visible:outline-2 focus-visible:outline-sky-500 ${
                    isSelected ? 'bg-sky-500/10' : 'hover:bg-slate-800/50'
                  }`}
                >
                  <td className="py-2.5 pr-2 font-mono-num font-semibold text-slate-300">
                    {s.rank === 1 ? (
                      <span className="inline-flex h-5 w-5 items-center justify-center rounded bg-sky-500/20 text-[11px] text-sky-400">
                        1
                      </span>
                    ) : (
                      <span className="pl-1.5 text-slate-500">{s.rank}</span>
                    )}
                  </td>
                  <td className="py-2.5 px-2">
                    <StintSequence compounds={s.compounds} size="xs" />
                  </td>
                  <td className="py-2.5 px-2 text-center font-mono-num text-slate-300">{s.stops}</td>
                  <td className="py-2.5 px-2 font-mono-num text-slate-200">
                    {s.pit_laps.map((l) => `L${l}`).join(', ')}
                  </td>
                  <td className="py-2.5 px-2 text-right font-mono-num font-medium text-slate-100">
                    {formatTotalMinutes(s.total_race_time_sec)}
                  </td>
                  <td className="py-2.5 px-2 text-right font-mono-num text-slate-300">
                    +{s.total_deg_sec.toFixed(1)}s
                  </td>
                  <td className="py-2.5 px-2 text-right font-mono-num text-slate-400">
                    +{s.pit_loss_total_sec.toFixed(1)}s
                  </td>
                  <td className="py-2.5 pl-2 text-right font-mono-num font-semibold">
                    {s.delta_to_best_sec <= 0.001 ? (
                      <span className="rounded bg-emerald-500/15 px-1.5 py-0.5 text-[11px] text-emerald-400">
                        BEST
                      </span>
                    ) : (
                      <span className="text-amber-300">{formatDelta(s.delta_to_best_sec)}</span>
                    )}
                  </td>
                </tr>
              )
            })}
            {!strategies.length && (
              <tr>
                <td colSpan={8} className="py-8 text-center text-slate-500">
                  Loading optimal strategies…
                </td>
              </tr>
            )}
          </tbody>
        </table>
      </div>
    </div>
  )
}

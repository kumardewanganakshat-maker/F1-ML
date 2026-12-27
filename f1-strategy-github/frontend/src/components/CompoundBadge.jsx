import { COMPOUND_META } from '../utils'

export function CompoundBadge({ compound, size = 'sm', showLabel = false }) {
  const meta = COMPOUND_META[compound] || COMPOUND_META.HARD
  const dim = size === 'xs' ? 'h-5 w-5 text-[10px]' : size === 'md' ? 'h-7 w-7 text-xs' : 'h-6 w-6 text-[11px]'

  return (
    <span className="inline-flex items-center gap-1.5">
      <span
        className={`inline-flex items-center justify-center rounded-full border-2 font-bold tracking-tight ${dim} ${meta.bg} ${meta.text} ${meta.border}`}
        title={meta.label}
      >
        {meta.code}
      </span>
      {showLabel && <span className="text-xs font-medium text-slate-300">{meta.label}</span>}
    </span>
  )
}

export function StintSequence({ compounds, size = 'xs' }) {
  return (
    <span className="inline-flex items-center gap-1">
      {compounds.map((c, idx) => (
        <span key={`${c}-${idx}`} className="inline-flex items-center gap-1">
          {idx > 0 && <span className="text-[10px] text-slate-600">→</span>}
          <CompoundBadge compound={c} size={size} />
        </span>
      ))}
    </span>
  )
}

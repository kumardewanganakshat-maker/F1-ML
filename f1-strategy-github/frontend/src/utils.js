export const COMPOUNDS = ['SOFT', 'MEDIUM', 'HARD']

export const COMPOUND_META = {
  SOFT: {
    code: 'S',
    label: 'Soft',
    color: '#ef4444',
    bg: 'bg-red-500/15',
    text: 'text-red-400',
    border: 'border-red-500/50',
  },
  MEDIUM: {
    code: 'M',
    label: 'Medium',
    color: '#eab308',
    bg: 'bg-yellow-500/15',
    text: 'text-yellow-300',
    border: 'border-yellow-500/50',
  },
  HARD: {
    code: 'H',
    label: 'Hard',
    color: '#e2e8f0',
    bg: 'bg-slate-200/12',
    text: 'text-slate-100',
    border: 'border-slate-300/45',
  },
}

export const CIRCUIT_LABELS = {
  Bahrain: 'Bahrain GP',
  Spain: 'Spanish GP',
  Britain: 'British GP',
  Italy: 'Italian GP (Monza)',
}

export function formatRaceTime(totalSeconds) {
  if (totalSeconds == null || Number.isNaN(totalSeconds)) return '—'
  const hrs = Math.floor(totalSeconds / 3600)
  const mins = Math.floor((totalSeconds % 3600) / 60)
  const secs = totalSeconds % 60
  const secStr = secs.toFixed(2).padStart(5, '0')
  if (hrs > 0) {
    return `${hrs}:${String(mins).padStart(2, '0')}:${secStr}`
  }
  return `${mins}:${secStr}`
}

export function formatTotalMinutes(totalSeconds) {
  if (totalSeconds == null || Number.isNaN(totalSeconds)) return '—'
  const mins = Math.floor(totalSeconds / 60)
  const secs = totalSeconds % 60
  return `${mins}:${secs.toFixed(2).padStart(5, '0')}`
}

export function formatLapTime(seconds) {
  if (seconds == null || Number.isNaN(seconds)) return '—'
  const mins = Math.floor(seconds / 60)
  const secs = seconds % 60
  return `${mins}:${secs.toFixed(3).padStart(6, '0')}`
}

export function formatDelta(delta, decimals = 2) {
  if (delta == null || Number.isNaN(delta)) return '—'
  const sign = delta > 0 ? '+' : delta < 0 ? '−' : ''
  return `${sign}${Math.abs(delta).toFixed(decimals)}s`
}

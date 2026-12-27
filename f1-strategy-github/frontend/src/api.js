const API_BASE = import.meta.env.VITE_API_URL || 'http://127.0.0.1:8000'

async function request(path, options = {}) {
  const res = await fetch(`${API_BASE}${path}`, {
    headers: { 'Content-Type': 'application/json' },
    ...options,
  })
  if (!res.ok) {
    let detail = `HTTP ${res.status}`
    try {
      const err = await res.json()
      if (err?.detail) detail = err.detail
    } catch {
      // ignore json parse failure
    }
    throw new Error(`${path}: ${detail}`)
  }
  return res.json()
}

export const getHealth = () => request('/health')
export const getCircuits = () => request('/circuits')
export const getMetrics = () => request('/metrics')

export const predictCurve = ({ circuit, stint = 2, fresh_tyre = true, max_laps = 30 }) =>
  request('/predict-curve', {
    method: 'POST',
    body: JSON.stringify({ circuit, stint, fresh_tyre, max_laps }),
  })

export const optimizeStrategy = ({ circuit, pit_loss_sec, top_n = 5, neutral_stint = 2 }) =>
  request('/optimize', {
    method: 'POST',
    body: JSON.stringify({ circuit, pit_loss_sec, top_n, neutral_stint }),
  })

export const simulateStrategy = ({ circuit, stints, total_laps, pit_loss_sec, neutral_stint = 2 }, signal) =>
  request('/simulate', {
    method: 'POST',
    body: JSON.stringify({ circuit, stints, total_laps, pit_loss_sec, neutral_stint }),
    signal,
  })

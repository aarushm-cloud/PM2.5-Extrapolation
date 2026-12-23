import base from './map-data.json'
import { getGrid, getSensors } from './api/client'
import { mapSnapshot } from './mapSnapshot.js'

// Use the existing public dashboard feeds, even on hosts without /api/pilot.
window.startMap(base, async () => {
  const signal = AbortSignal.timeout(55000)
  const [feed, grid] = await Promise.all([getSensors(signal), getGrid(signal).catch(() => null)])
  return mapSnapshot(feed, grid)
})

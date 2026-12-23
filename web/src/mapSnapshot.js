// The grid is generated separately from the sensor list. Its timestamp describes
// the model run. The list timestamp describes the response, not the sample age.
const limitKm = 10
const hour = 3600000

export function mapSnapshot(feed, model, now = Date.now()) {
  const checked = Date.parse(feed.timestamp)
  if (!Number.isFinite(checked) || now - checked > 600000 || checked > now + 60000)
    throw new Error('Sensor response is out of date')

  const sensors = []
  for (const { lat, lon, pm25, source, epa_corrected } of feed.sensors) {
    if (![lat, lon, pm25].every(Number.isFinite) || pm25 < 0 ||
        lat < 32.55 || lat > 33.08 || lon < -97.05 || lon > -96.46) continue
    const open = source === 'openaq'
    if (!open && !(source === 'purpleair' && epa_corrected === 1)) continue
    sensors.push({
      lat: +lat.toFixed(2), lon: +lon.toFixed(2), value: pm25,
      source: open ? 'OpenAQ' : 'PurpleAir',
    })
  }
  if (!sensors.length) throw new Error('No usable readings')

  const snapshot = {
    sensors, monitors: [], limitKm, time: feed.timestamp, expires: checked + 600000,
    width: 1, height: 1, grid: [-10], readingsOnly: true,
  }
  const sites = new Set(sensors.map(s => s.lat + ',' + s.lon))
  if (sites.size < 5) return { ...snapshot, sparse: true }
  const time = model?.timestamp ?? model?.generated_at
  const generated = Date.parse(time)
  if (!Number.isFinite(generated) || now - generated >= hour || generated > now + 60000)
    return snapshot

  const { lats, lons, pm25 } = model
  // Reject unexpected grid geometry rather than displaying it over the wrong roads.
  const axis = (a, lo, hi) => Array.isArray(a) && a.length > 1 &&
    a.every((v,i) => Number.isFinite(v) && Math.abs(v - (lo + (hi-lo)*i/(a.length-1))) < 0.00001)
  if (!axis(lats,32.55,33.08) || !axis(lons,-97.05,-96.46) ||
      !Array.isArray(pm25) || pm25.length !== lats.length ||
      !pm25.every(row => Array.isArray(row) && row.length === lons.length)) return snapshot

  // API rows run south to north. The map starts at the north edge.
  const grid = []
  for (let i = lats.length - 1; i >= 0; --i) {
    for (let j = 0; j < lons.length; ++j) {
      const v = pm25[i][j]
      const covered = sensors.some(s =>
        ((lats[i]-s.lat)*111)**2 + ((lons[j]-s.lon)*93.32)**2 <= limitKm**2)
      grid.push(covered && Number.isFinite(v) && v >= 0 ? Math.round(10*v) : -10)
    }
  }
  return {
    ...snapshot, width: lons.length, height: lats.length, grid, time, readingsOnly: false,
    expires: Math.min(snapshot.expires, generated + hour),
  }
}

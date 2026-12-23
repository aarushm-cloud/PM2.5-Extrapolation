"""2D map served at /map in the main app, or standalone at / for local use."""
import time
from datetime import datetime, timedelta, timezone
from functools import lru_cache
from pathlib import Path
from threading import Lock

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse, JSONResponse

from data.ingestion.pilot import observations, references
from engine.pilot import public_snapshot

ROOT = Path(__file__).resolve().parents[1] / 'web'
app = FastAPI(title='AERIA Dallas pilot')
_lock = Lock()
_cache = {}


@lru_cache(maxsize=1)
def page():
    # The standalone app and offline replay embed the same map as the Vite build.
    data = (ROOT / 'src/map-data.json').read_text().replace('<', r'\u003c')
    return (ROOT / 'map.html').read_text().replace(
        '<script type="module" src="/src/map.js"></script>',
        f'<script>startMap({data});</script>',
    )


@app.get('/', response_class=HTMLResponse)
def index():
    return page()


@app.get('/api/health')
def health():
    return {'status':'ok'}


@app.get('/api/pilot')
def snapshot():
    # One worker, one upstream refresh at most every ten minutes. Recheck
    # per-sensor age even on warm hits. Never fall back to historical samples.
    with _lock:
        if time.monotonic() >= _cache.get('until',0):
            _cache.clear()
            _cache['until'] = time.monotonic()+60
            try:
                df = observations()
                monitors = references(datetime.now(timezone.utc))
                _cache.update(df=df, monitors=monitors, until=time.monotonic()+600)
            except Exception:
                raise HTTPException(503, 'Sensor feed unavailable. Check AirNow.')
        if 'df' not in _cache:
            raise HTTPException(503, 'Sensor feed unavailable. Check AirNow.')
        now = datetime.now(timezone.utc)
        df = _cache['df']
        fresh = df[df.timestamp.between(now-timedelta(hours=1),now)]
        monitors = [m if not m['time'] or now-datetime.fromisoformat(m['time']) <= timedelta(minutes=190)
                    else dict(m,time=None,value=None) for m in _cache['monitors']]
        try:
            result = public_snapshot(fresh, now, monitors, live=True)
        except ValueError:
            raise HTTPException(503, 'Too few recent readings. Check AirNow.')
        return JSONResponse(result, headers={'Cache-Control':'no-store'})

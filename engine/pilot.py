"""The public view is computed entirely from approximate positions."""
import numpy as np
import pandas as pd

from config import BBOX
from engine.neighborhood import baseline, distances, estimate

WIDTH, HEIGHT = 111, 119
COVERAGE_KM = 10.
MIN_SITES = 5


def public_snapshot(df, timestamp, monitors=(), *, live=False):
    """No identifiers, names, or unrounded private locations cross this boundary."""
    xy = df[['lat', 'lon']].to_numpy(dtype=float).round(2)
    values = df.pm25.to_numpy(dtype=float)
    sparse = len(set(map(tuple, xy))) < MIN_SITES
    if not len(xy) or (sparse and not live):
        raise ValueError('Too few distinct sites for a Dallas estimate')
    if not (np.isfinite(xy).all() and np.isfinite(values).all() and (values >= 0).all()):
        raise ValueError('Invalid observations')
    stations = []
    for i, (lat, lon) in enumerate(xy):
        row = df.iloc[i]
        stations.append(dict(lat=lat, lon=lon, value=round(float(values[i]),1),
                             time=pd.Timestamp(row['timestamp']).isoformat()))
    result = dict(time=timestamp.isoformat(), sensors=stations, monitors=list(monitors),
                  width=WIDTH, height=HEIGHT, limitKm=COVERAGE_KM)
    if sparse:
        # Still show individual observations during a partial feed outage.
        return dict(result, readingsOnly=True, grid=[-10] * (WIDTH * HEIGHT))

    xs = np.linspace(BBOX['west'], BBOX['east'], WIDTH)
    ys = np.linspace(BBOX['north'], BBOX['south'], HEIGHT)
    xx, yy = np.meshgrid(xs, ys)
    km = distances(np.column_stack([yy.ravel(), xx.ravel()]), xy)
    outside = km.min(axis=1) > COVERAGE_KM

    def pack(grid):
        grid[outside] = -1.
        return np.rint(grid * 10).astype(int).tolist()

    result['grid'] = pack(baseline(values, km))
    if not live:
        result['candidate'] = pack(estimate(values, km))
    return result

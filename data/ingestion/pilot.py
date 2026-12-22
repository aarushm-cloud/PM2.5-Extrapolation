"""Small on-demand feed for the independent pilot. Reuses the archive's QC."""
from datetime import datetime, timedelta, timezone
import math

import pandas as pd
import requests

from config import BBOX, PURPLEAIR_BASE_URL
from data.corrections import apply_epa_correction
from data.ingestion.purpleair import PM25_RAW_SATURATION_THRESHOLD, get_api_key


def approved(payload, now):
    rows = []
    for fields in payload.get('data', []):
        record = dict(zip(payload['fields'], fields))
        try:
            a, b, rh, lat, lon, seen, kind, sid = (float(record[key]) for key in (
                'pm2.5_cf_1_a','pm2.5_cf_1_b','humidity','latitude','longitude',
                'last_seen','location_type','sensor_index'))
            if not all(math.isfinite(n) for n in (a,b,rh,lat,lon,seen,kind,sid)):
                continue
            if kind != 0 or min(a,b) < 0 or not 0 <= rh <= 100:
                continue
            if not BBOX['west'] <= lon <= BBOX['east'] or not BBOX['south'] <= lat <= BBOX['north']:
                continue
            if not 0 <= now.timestamp() - seen <= 3600:
                continue
            avg = (a+b)/2
            if abs(a-b) > .5*avg or avg > PM25_RAW_SATURATION_THRESHOLD:
                continue
            rows.append(dict(sensor_id=int(sid), lat=lat, lon=lon, humidity=rh, pm25=avg,
                             timestamp=datetime.fromtimestamp(seen,timezone.utc)))
        except (TypeError, KeyError, ValueError, OverflowError):
            continue
    if not rows:
        raise ValueError('No recent paired readings')
    df = pd.DataFrame(rows).sort_values('timestamp').drop_duplicates('sensor_id',keep='last')
    return apply_epa_correction(df)


def observations():
    params = dict(nwlng=BBOX['west'], nwlat=BBOX['north'], selng=BBOX['east'],
                  selat=BBOX['south'], location_type=0, max_age=3600,
                  fields='sensor_index,latitude,longitude,last_seen,location_type,pm2.5_cf_1_a,pm2.5_cf_1_b,humidity')
    response = requests.get(PURPLEAIR_BASE_URL+'/sensors', params=params,
                            headers={'X-API-Key':get_api_key()},timeout=15)
    response.raise_for_status()
    return approved(response.json(), datetime.now(timezone.utc))


# Rounded public monitor positions. Compare them separately from the model inputs.
SITES = {'Dallas Bexar Street':(32.74504,-96.75339), 'Dallas Hinton St':(32.82,-96.86)}
SITE_NAMES = {'481131096':'Dallas Bexar Street', '481130069':'Dallas Hinton St'}


def airnow_rows(text, now):
    for line in text.splitlines():
        fields = [v.strip() for v in line.split('|')]
        if len(fields)<9 or fields[5:7] != ['PM2.5','UG/M3']:
            continue
        site = SITE_NAMES.get(fields[2].removeprefix('840'))
        if not site:
            continue
        try:
            start = datetime.strptime(' '.join(fields[:2]),'%m/%d/%y %H:%M').replace(tzinfo=timezone.utc)
            value=float(fields[7])
        except ValueError:
            continue
        age=now-(start+timedelta(hours=1))
        if timedelta(0) <= age <= timedelta(minutes=130) and math.isfinite(value) and value>=0:
            yield dict(name=site, value=value, time=start.isoformat())


def references(now):
    latest = {}
    for lag in (1,2,3):
        hour = now - timedelta(hours=lag)
        url = hour.strftime('https://files.airnowtech.org/airnow/%Y/%Y%m%d/HourlyData_%Y%m%d%H.dat')
        try:
            resp = requests.get(url, timeout=4)
            resp.raise_for_status()
            for row in airnow_rows(resp.text, now):
                if row['name'] not in latest or row['time'] > latest[row['name']]['time']:
                    latest[row['name']] = row
        except requests.RequestException:
            continue
        if len(latest) == len(SITES):
            break
    return [dict(lat=lat,lon=lon,name=name,value=latest.get(name,{}).get('value'),
                 time=latest.get(name,{}).get('time')) for name,(lat,lon) in SITES.items()]

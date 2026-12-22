"""The public 2D page can be opened without the 3D scene or a second service."""
from datetime import datetime, timedelta, timezone

from fastapi.testclient import TestClient
import pandas as pd

from api import pilot
from api.main import app
from data.ingestion import pilot as feed


def _readings(n):
    now = datetime.now(timezone.utc)
    return pd.DataFrame([
        dict(timestamp=now, sensor_id=i, name="Private label", lat=32.70123+i*.02,
             lon=-96.70045, pm25=5+i) for i in range(n)
    ])


def test_app_map_uses_current_readings_and_handles_partial_outage(monkeypatch):
    client = TestClient(app)
    monkeypatch.setattr(pilot, '_cache', {})
    monkeypatch.setattr(pilot, 'references', lambda now: [])
    df = _readings(6)
    monkeypatch.setattr(pilot, 'observations', lambda: df)
    page = client.get('/map')
    assert page.status_code == 200 and 'text/html' in page.headers['content-type']
    assert '/*MAP_DATA*/' not in page.text and '/*ARCHIVE*/null' in page.text
    assert "fetch('/api/pilot'" in page.text and '75201' in page.text
    response = client.get('/api/pilot')
    assert response.status_code == 200 and 'Private label' not in response.text
    assert response.headers['Cache-Control'] == 'no-store'
    assert max(response.json()['grid']) > 0
    df.loc[2:, 'timestamp'] -= timedelta(hours=2)
    sparse = client.get('/api/pilot')
    assert sparse.status_code == 200
    assert len(sparse.json()['sensors']) == 2
    assert sparse.json()['readingsOnly']
    assert max(sparse.json()['grid']) < 0
    df['timestamp'] -= timedelta(hours=2)
    assert client.get('/api/pilot').status_code == 503


def test_requests_all_fields_used_for_correction(monkeypatch):
    values = {'sensor_index': 31, 'latitude': 32.78, 'longitude': -96.81,
              'last_seen': datetime.now(timezone.utc).timestamp(), 'location_type': 0,
              'pm2.5_cf_1_a': 11, 'pm2.5_cf_1_b': 13, 'humidity': 50}

    class Reply:
        def __init__(self, fields):
            self.fields = fields

        def raise_for_status(self):
            pass

        def json(self):
            return {'fields': self.fields, 'data': [[values[k] for k in self.fields]]}

    def get(url, *, params, headers, timeout):
        fields = params['fields'].split(',')
        assert set(values) <= set(fields)
        return Reply(fields)

    monkeypatch.setattr(feed, 'get_api_key', lambda: 'fixture')
    monkeypatch.setattr(feed.requests, 'get', get)
    df = feed.observations()
    assert df.sensor_id.tolist() == [31]
    assert round(df.pm25.iloc[0], 2) == 7.70

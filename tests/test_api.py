import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fastapi.testclient import TestClient
from app.main import app
from fastapi.testclient import TestClient
from app.main import app

client = TestClient(app)

VALID_PAYLOAD = {
    "rooms": 3,
    "members": 4,
    "ac_hours_per_day": 6.5,
    "avg_temp_c": 32.0,
    "house_area_sqft": 1500.0,
    "solar_kw": 2.0,
    "connection": "domestic",
    "feeder": "Feeder-1",
}


def test_health():
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json()["status"] == "ok"


def test_predict_valid():
    resp = client.post("/predict", json=VALID_PAYLOAD)
    assert resp.status_code == 200
    body = resp.json()
    assert "prediction" in body
    assert isinstance(body["prediction"], float)


def test_predict_rejects_high_temp():
    bad = dict(VALID_PAYLOAD, avg_temp_c=70.0)
    resp = client.post("/predict", json=bad)
    assert resp.status_code == 422


def test_predict_rejects_negative_solar():
    bad = dict(VALID_PAYLOAD, solar_kw=-1.5)
    resp = client.post("/predict", json=bad)
    assert resp.status_code == 422
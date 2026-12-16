import json
from urllib.request import urlopen


def test_router_health():
    with urlopen("http://router:5001/health", timeout=10) as response:
        assert response.status == 200
        assert json.load(response) == {"status": "ok"}


def test_tracking_server():
    with urlopen("http://mlflow:5000/health", timeout=10) as response:
        assert response.status == 200


def test_airflow_health():
    with urlopen("http://airflow:8080/health", timeout=10) as response:
        health = json.load(response)
    assert health["metadatabase"]["status"] == "healthy"
    assert health["scheduler"]["status"] == "healthy"

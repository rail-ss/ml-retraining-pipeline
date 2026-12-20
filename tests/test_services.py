import json
from urllib.request import urlopen


def test_router_health():
    with urlopen("http://router:5001/health", timeout=10) as response:
        assert response.status == 200
        health = json.load(response)
    # The router is up even without a Production model; readiness is reported separately.
    assert health["status"] == "ok" and isinstance(health["ready"], bool)
    assert health["mode"] in ("ab", "a_only", "unavailable")


def test_tracking_server():
    with urlopen("http://mlflow:5000/health", timeout=10) as response:
        assert response.status == 200


def test_airflow_health():
    with urlopen("http://airflow:8080/health", timeout=10) as response:
        health = json.load(response)
    assert health["metadatabase"]["status"] == "healthy"
    assert health["scheduler"]["status"] == "healthy"

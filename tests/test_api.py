import pytest
from fastapi.testclient import TestClient

from api import app

TEXT = "Someone used my credit card for three charges of $212.40 and the bank has not answered me."


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


def test_health(client):
    assert client.get("/health").json() == {"status": "ok"}


def test_predict(client):
    r = client.post("/predict", json={"text": TEXT}).json()
    assert r["category"] == "Credit card"
    assert 0 <= r["relief_chance"] <= 1


def test_short_text_is_refused(client):
    assert client.post("/predict", json={"text": "bad"}).status_code == 422


def test_a_case_needs_one_human_decision(client):
    case = client.post("/cases", json={"text": TEXT}).json()
    url = f"/cases/{case['case_id']}"
    assert client.get(url).json()["status"] == "waiting"
    decision = {"approve": True, "staff": "Asha", "reply": "Dear customer, we are checking this [1]."}
    done = client.post(url + "/decision", json=decision).json()
    assert done["status"] == "approved" and done["staff"] == "Asha"
    assert client.post(url + "/decision", json=decision).status_code == 409       # not twice


def test_unknown_case(client):
    assert client.get("/cases/99999").status_code == 404

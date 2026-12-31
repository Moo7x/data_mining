import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.config import settings
from app.model.predictor import Predictor
from app.schemas import PredictRequest, PredictResponse

VEHICLE = {"make": "Ford", "model": "Fiesta", "fuel": "Petrol", "first_use_date": "2014-03-01",
           "mileage": 82000, "test_date": "2025-10-14"}


@pytest.fixture(scope="module")
def client():
    # the prediction endpoint on its own, so the test needs no database or language model
    predictor = Predictor(settings.artifacts_dir)
    app = FastAPI()

    @app.post("/predict", response_model=PredictResponse)
    def predict(body: PredictRequest):
        previous = body.previous_test.model_dump() if body.previous_test else None
        return predictor.predict(body.vehicle.model_dump(), previous)

    return TestClient(app)


def test_prediction_is_a_probability_with_ranked_areas(client):
    body = client.post("/predict", json={"vehicle": VEHICLE}).json()
    assert 0 < body["fail_probability"] < 1
    assert body["risk_band"] in {"low", "medium", "high"}
    probabilities = [a["probability"] for a in body["problem_areas"]]
    assert len(probabilities) == 8 and probabilities == sorted(probabilities, reverse=True)
    assert body["used_previous_test"] is False


def test_older_car_with_more_miles_is_riskier(client):
    newer = client.post("/predict", json={"vehicle": dict(VEHICLE, first_use_date="2021-03-01", mileage=20000)}).json()
    older = client.post("/predict", json={"vehicle": dict(VEHICLE, first_use_date="2008-03-01", mileage=140000)}).json()
    assert older["fail_probability"] > newer["fail_probability"]


def test_failed_previous_test_raises_the_risk(client):
    passed = client.post("/predict", json={"vehicle": VEHICLE, "previous_test": {"result": "pass"}}).json()
    failed = client.post("/predict", json={"vehicle": VEHICLE, "previous_test": {
        "result": "fail", "failed_areas": ["lamps", "suspension"], "advisory_areas": ["tyres", "brakes", "brakes"]}}).json()
    assert failed["fail_probability"] > passed["fail_probability"]
    assert failed["used_previous_test"] is True


def test_unknown_make_and_model_still_get_a_prediction(client):
    response = client.post("/predict", json={"vehicle": dict(VEHICLE, make="Zorvex", model="Blaster")})
    assert response.status_code == 200


@pytest.mark.parametrize("change", [
    {"mileage": "many"}, {"mileage": 900000}, {"mileage": 0}, {"fuel": "Coal"},
    {"first_use_date": "2031-01-01"}, {"first_use_date": "1900-01-01"}, {"engine_cc": 120}, {"postcode_area": "12"},
])
def test_invalid_input_is_rejected(client, change):
    assert client.post("/predict", json={"vehicle": dict(VEHICLE, **change)}).status_code == 422

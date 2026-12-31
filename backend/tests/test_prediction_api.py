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


def test_previous_test_must_fit_the_vehicle(client):
    def status(previous):
        return client.post("/predict", json={"vehicle": VEHICLE, "previous_test": previous}).status_code

    assert status({"result": "pass", "mileage": 75000, "test_date": "2024-10-10"}) == 200
    assert status({"result": "pass", "mileage": 300000}) == 422                    # more than the car has now
    assert status({"result": "pass", "test_date": "2026-01-01"}) == 422            # after this test
    assert status({"result": "pass", "test_date": "2010-01-01"}) == 422            # before first registration
    assert status({"result": "pass", "failed_areas": ["brakes"]}) == 422           # a pass has no failure items


def test_unknown_make_is_reported_and_not_given_as_a_reason(client):
    vehicle = {**VEHICLE, "make": "Zorvex", "model": "Blaster"}
    body = client.post("/predict", json={"vehicle": vehicle}).json()
    assert any("ZORVEX" in note for note in body["notes"])
    assert all(factor["feature"] not in ("make", "model") for factor in body["factors"])


def test_a_last_test_long_ago_is_treated_as_a_year_ago_and_said_so(client):
    recent = client.post("/predict", json={"vehicle": VEHICLE, "previous_test": {"result": "pass"}}).json()
    old = client.post("/predict", json={"vehicle": VEHICLE,
                                        "previous_test": {"result": "pass", "test_date": "2019-10-01"}}).json()
    assert old["fail_probability"] == recent["fail_probability"]
    assert any("year ago" in note for note in old["notes"]) and not recent["notes"]


def test_make_and_model_accept_names_only(client):
    for bad in ("Ford\nX", "<b>Ford</b>", "[link](http://x)", "*bold*"):
        assert client.post("/predict", json={"vehicle": {**VEHICLE, "make": bad}}).status_code == 422, bad
    for good in ("Mercedes-Benz", "Land Rover", "Citroën", "MG", "3 Series", "C4 Picasso (7 seats)"):
        field = "model" if any(c.isdigit() or c == "(" for c in good) else "make"
        assert client.post("/predict", json={"vehicle": {**VEHICLE, field: good}}).status_code == 200, good


def test_without_a_previous_test_no_factor_mentions_the_last_mot(client):
    body = client.post("/predict", json={"vehicle": {**VEHICLE, "make": "Toyota", "model": "Yaris"}}).json()
    assert all("last MOT" not in factor["description"] for factor in body["factors"])

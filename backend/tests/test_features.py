import pandas as pd

from app.model.features import AREAS, HISTORY, request_to_record

VEHICLE = {"make": "ford", "model": " Fiesta ", "fuel": "Petrol", "first_use_date": "2015-10-14",
           "mileage": 80000, "test_date": "2025-10-14"}


def previous(**fields):
    return {"result": "pass", "test_date": None, "mileage": None, "advisories": None, "advisory_areas": [],
            "failed_areas": [], "minor_defects": 0, **fields}


def test_make_and_model_are_normalised_like_the_training_data():
    record = request_to_record(VEHICLE)
    assert (record["make"], record["model"]) == ("FORD", "FIESTA")
    assert record["has_history"] == 0


def test_advisory_count_follows_the_listed_areas_when_no_count_is_given():
    record = request_to_record(VEHICLE, previous(advisory_areas=["tyres", "brakes", "tyres"]))
    assert record["prev_n_adv"] == 3
    assert record["prev_adv_tyres"] == 2 and record["prev_adv_brakes"] == 1


def test_a_stated_count_larger_than_the_list_is_kept():
    assert request_to_record(VEHICLE, previous(advisories=5, advisory_areas=["tyres"]))["prev_n_adv"] == 5


def test_a_failed_test_has_at_least_one_failure_item():
    assert request_to_record(VEHICLE, previous(result="fail"))["prev_n_fail"] == 1
    assert request_to_record(VEHICLE, previous(result="fail", failed_areas=["lamps", "brakes"]))["prev_n_fail"] == 2


def test_no_history_column_is_left_empty_when_a_previous_test_is_given():
    record = request_to_record(VEHICLE, previous(result="fail"))
    for column in HISTORY:
        assert column in record and not pd.isna(record[column]), column
    assert record["days_since_prev"] == 365
    assert abs(record["miles_since_prev"] - 8000) <= 10   # one year of this car's average mileage


def test_given_date_and_mileage_of_the_last_test_are_used():
    record = request_to_record(VEHICLE, previous(test_date="2024-10-10", mileage=73500))
    assert record["days_since_prev"] == 369
    assert record["miles_since_prev"] == 6500
    assert all(record[f"prev_fail_{area}"] == 0 for area in AREAS)

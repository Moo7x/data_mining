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


def test_a_missing_engine_size_is_filled_per_make_and_model():
    import pandas as pd

    from app.model.features import FUELS, model_frame

    encoders = {"categories": {"make": ["FORD", "TESLA"], "model": ["FIESTA", "MODEL 3"], "fuel": FUELS}, "prior": 0.28,
                "area_rate": {}, "engine_median": 1596.0, "engine_by_model": {"FORD FIESTA": 1242.0}}
    rows = pd.DataFrame({"make": ["FORD", "FORD", "TESLA", "FORD", "TESLA"], "model": ["FIESTA", "RARE ONE", "MODEL 3", "FIESTA", "MODEL 3"],
                         "fuel": ["Petrol", "Petrol", "Electric", "Petrol", "Electric"], "cylinder_capacity": [None, None, None, 999, 1500]})
    sizes = model_frame(rows, encoders)["cylinder_capacity"].tolist()
    # usual size of the model, overall median, electric, given value, electric with a value typed by mistake
    assert sizes == [1242.0, 1596.0, 0.0, 999.0, 0.0]


def test_typed_names_are_matched_to_the_spelling_of_the_data():
    from app.model.features import dvsa_names

    known = {"make": ["MERCEDES-BENZ", "VOLKSWAGEN", "BMW"], "model": ["C", "GOLF", "3 SERIES"]}
    assert dvsa_names("Mercedes", "C-Class", known) == ("MERCEDES-BENZ", "C")
    assert dvsa_names("vw", " golf ", known) == ("VOLKSWAGEN", "GOLF")
    assert dvsa_names("BMW", "3-series", known) == ("BMW", "3 SERIES")
    assert dvsa_names("Ford", "Unknown One", known) == ("FORD", "UNKNOWN ONE")

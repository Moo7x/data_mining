"""Feature definitions shared by the training notebook and the API.

The notebook fits the encoders on the training data and stores them next to
the model, and the API builds the same columns from a single request with the
functions below. One column is not prepared identically: a missing engine size
was filled per make and model in the training month, and is filled with the
overall training median here (see section 10 of the notebook).
"""

from datetime import date

import numpy as np
import pandas as pd

# Problem areas, in the order used for the per-area models. Each one maps to
# the chapter of the MOT inspection manual that covers it.
AREAS = {
    "lamps": {"label": "Lamps and electrical equipment", "manual_section": "4"},
    "suspension": {"label": "Suspension", "manual_section": "5.3"},
    "tyres": {"label": "Tyres", "manual_section": "5.2"},
    "brakes": {"label": "Brakes", "manual_section": "1"},
    "visibility": {"label": "Visibility (windscreen, wipers, washers)", "manual_section": "3"},
    "body": {"label": "Body, chassis and structure", "manual_section": "6"},
    "emissions": {"label": "Noise, emissions and leaks", "manual_section": "8"},
    "steering": {"label": "Steering", "manual_section": "2"},
}

FUELS = ["Petrol", "Diesel", "Hybrid", "Electric", "Other"]

NUMERIC = ["age_years", "test_mileage", "miles_per_year", "cylinder_capacity"]
CATEGORICAL = ["make", "model", "fuel"]
HISTORY = (
    ["has_history", "prev_fail", "prev_n_adv", "prev_n_fail", "prev_n_minor", "days_since_prev", "miles_since_prev"]
    + [f"prev_adv_{area}" for area in AREAS]
    + [f"prev_fail_{area}" for area in AREAS]
)
FEATURES = NUMERIC + HISTORY + ["area_rate"] + CATEGORICAL

MIN_CATEGORY_COUNT = 50
AREA_SMOOTHING = 200


def add_vehicle_features(df):
    """Derive age and yearly mileage from the raw test record."""
    df = df.copy()
    if "age_years" not in df:
        df["age_years"] = (pd.to_datetime(df["test_date"]) - pd.to_datetime(df["first_use_date"])).dt.days / 365.25
    df["miles_per_year"] = df["test_mileage"] / df["age_years"].clip(lower=0.5)
    return df


def fit_encoders(train):
    """Learn everything that must be frozen at training time."""
    categories = {}
    for column in ("make", "model"):
        counts = train[column].value_counts()
        categories[column] = sorted(counts[counts >= MIN_CATEGORY_COUNT].index)
    categories["fuel"] = FUELS

    prior = float(train["fail"].mean())
    by_area = train.groupby("postcode_area")["fail"].agg(["sum", "count"])
    area_rate = (by_area["sum"] + AREA_SMOOTHING * prior) / (by_area["count"] + AREA_SMOOTHING)

    engine = train[train["cylinder_capacity"] > 0]
    return {
        "categories": categories,
        "prior": prior,
        "area_rate": {k: float(v) for k, v in area_rate.items()},
        "engine_median": float(engine["cylinder_capacity"].median()),
    }


def model_frame(df, encoders):
    """Return the model input: the FEATURES columns with frozen encodings."""
    X = pd.DataFrame(index=df.index)
    for column in NUMERIC + HISTORY:
        X[column] = pd.to_numeric(df[column], errors="coerce") if column in df else np.nan
    X["has_history"] = X["has_history"].fillna(0)

    electric = df["fuel"] == "Electric"
    X.loc[electric & X["cylinder_capacity"].isna(), "cylinder_capacity"] = 0
    X["cylinder_capacity"] = X["cylinder_capacity"].fillna(encoders["engine_median"])

    areas = df["postcode_area"] if "postcode_area" in df else pd.Series(np.nan, index=df.index)
    X["area_rate"] = areas.map(encoders["area_rate"]).astype(float).fillna(encoders["prior"])

    for column in CATEGORICAL:
        levels = encoders["categories"][column]
        X[column] = pd.Categorical(df[column].where(df[column].isin(levels)), categories=levels)
    return X[FEATURES]


TRAINED_GAP_DAYS = (300, 430)   # the training pairs lie between 336 and 394 days apart


def request_to_record(vehicle, previous=None, today=None):
    """Flatten an API request into one raw row with the training column names."""
    test_date = vehicle.get("test_date") or today or date.today()
    record = {
        "make": str(vehicle["make"]).strip().upper(),
        "model": str(vehicle["model"]).strip().upper(),
        "fuel": vehicle["fuel"],
        "test_date": pd.Timestamp(test_date),
        "first_use_date": pd.Timestamp(vehicle["first_use_date"]),
        "test_mileage": vehicle["mileage"],
        "cylinder_capacity": vehicle.get("engine_cc"),
        "postcode_area": (vehicle.get("postcode_area") or "").strip().upper() or None,
        "has_history": 0,
    }
    if previous:
        # In the training data every car with a previous test has all of these columns filled.
        # What the user leaves out is therefore given the value it most plausibly has, never left
        # empty: counts follow the areas listed, a failed test has at least one failure item, and
        # the last test is taken to be a year ago with the car's usual yearly mileage in between.
        advisories = previous.get("advisory_areas") or []
        failures = previous.get("failed_areas") or []
        failed = previous["result"] == "fail"
        age_years = max((record["test_date"] - record["first_use_date"]).days / 365.25, 0.5)
        record.update({
            "has_history": 1,
            "prev_fail": int(failed),
            "prev_n_adv": max(previous.get("advisories") or 0, len(advisories)),
            "prev_n_fail": max(len(failures), int(failed)),
            "prev_n_minor": previous.get("minor_defects") or 0,
            "days_since_prev": 365,
            "miles_since_prev": round(vehicle["mileage"] / age_years),
        })
        if previous.get("test_date"):
            days = (record["test_date"] - pd.Timestamp(previous["test_date"])).days
            # the model only saw tests about a year apart; any other gap is treated as a year
            record["days_since_prev"] = days if TRAINED_GAP_DAYS[0] <= days <= TRAINED_GAP_DAYS[1] else 365
        if previous.get("mileage") is not None:
            gap = vehicle["mileage"] - previous["mileage"]
            # same rule as in training (notebook section 9): an implausible gap is left empty
            record["miles_since_prev"] = gap if 0 <= gap <= 100_000 else float("nan")
        for area in AREAS:
            record[f"prev_adv_{area}"] = advisories.count(area)
            record[f"prev_fail_{area}"] = failures.count(area)
    return record

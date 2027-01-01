import json
from pathlib import Path

import joblib
import pandas as pd

from .features import (AREAS, FEATURES, HISTORY, TRAINED_GAP_DAYS, add_vehicle_features, dvsa_names, model_frame, percent,
                       request_to_record)

FEATURE_TEXT = {
    "age_years": lambda r: f"the car is {r['age_years']:.0f} years old",
    "test_mileage": lambda r: f"it has covered {r['test_mileage']:,.0f} miles",
    "miles_per_year": lambda r: f"it averages {r['miles_per_year']:,.0f} miles a year",
    "cylinder_capacity": lambda r: "its engine size",
    "make": lambda r: f"the make ({r['make']})",
    "model": lambda r: f"the model ({r['model']})",
    "fuel": lambda r: f"the fuel type ({r['fuel'].lower()})",
    "area_rate": lambda r: "the failure rate of test centres in that postcode area",
    "has_history": lambda r: "whether a previous test was supplied",
    "prev_fail": lambda r: "it failed its last MOT" if r.get("prev_fail") else "it passed its last MOT",
    "prev_n_adv": lambda r: f"{int(r.get('prev_n_adv') or 0)} advisory notes at the last MOT",
    "prev_n_fail": lambda r: f"{int(r.get('prev_n_fail') or 0)} failure items at the last MOT",
    "prev_n_minor": lambda r: "minor defects at the last MOT",
    "days_since_prev": lambda r: "the time since the last MOT",
    "miles_since_prev": lambda r: "the mileage driven since the last MOT",
}


class Predictor:
    """Loads the saved models once and turns a request into a prediction."""

    def __init__(self, artifacts_dir):
        artifacts_dir = Path(artifacts_dir)
        bundle = joblib.load(artifacts_dir / "mot_model.joblib")
        self.fail_model = bundle["fail_model"]
        self.area_models = bundle["area_models"]
        self.encoders = bundle["encoders"]
        self.bands = bundle["bands"]
        self.area_rates = bundle["area_base_rates"]
        self.info = json.loads((artifacts_dir / "model_info.json").read_text(encoding="utf-8"))
        names = artifacts_dir / "vehicle_names.json"        # makes and their models, for the pick-lists of the page
        self.vehicle_names = json.loads(names.read_text(encoding="utf-8")) if names.exists() else {}

    def _band(self, probability):
        """The band of the whole percentage the user is shown, so a displayed 14 is low and a displayed 15 is medium."""
        shown = percent(round(probability, 3))
        if shown < percent(self.bands["low_below"]):
            return "low"
        if shown >= percent(self.bands["high_from"]):
            return "high"
        return "medium"

    def _factors(self, X, record, limit=4):
        contributions = self.fail_model.booster_.predict(X, pred_contrib=True)[0][:-1]
        ranked = sorted(zip(FEATURES, contributions), key=lambda item: abs(item[1]), reverse=True)
        factors = []
        for feature, value in ranked:
            if abs(value) < 0.02 or len(factors) == limit:
                break
            if feature in ("make", "model") and record[feature] not in self.encoders["categories"][feature]:
                continue        # a name the model does not know is not a reason it can give
            if feature == "cylinder_capacity" and (pd.isna(record.get("cylinder_capacity")) or record.get("fuel") == "Electric"):
                continue        # an engine size nobody gave is not a reason to show
            if feature == "area_rate" and not record.get("postcode_area"):
                continue        # nor is the area of a garage nobody named
            if feature in HISTORY and not record.get("has_history"):
                continue        # without a previous test these columns are empty, not zero
            if feature.startswith(("prev_adv_", "prev_fail_")):
                kind, area = feature.split("_")[1], feature.split("_", 2)[2]
                noun = "advisory notes" if kind == "adv" else "failure items"
                text = f"{noun} on {AREAS[area]['label'].lower()} at the last MOT"
            else:
                text = FEATURE_TEXT[feature](record)
            factors.append({"feature": feature, "description": text, "effect": "raises" if value > 0 else "lowers"})
        return factors

    def _notes(self, record, previous):
        notes = []
        unknown = [name for name in ("make", "model") if record[name] not in self.encoders["categories"][name]]
        if unknown:
            names = " and ".join(f"the {name} {record[name]}" for name in unknown)
            notes.append(f"The data has too few tests of {names}, so the estimate rests on age, mileage and fuel.")
        if previous and previous.get("test_date"):
            days = (record["test_date"] - pd.Timestamp(previous["test_date"])).days
            if not TRAINED_GAP_DAYS[0] <= days <= TRAINED_GAP_DAYS[1]:
                notes.append("The last MOT was not about a year before this test; the model treats it as a test from a year ago.")
        return notes

    def predict(self, vehicle, previous=None):
        make, model = dvsa_names(vehicle["make"], vehicle["model"], self.encoders["categories"])
        record = request_to_record({**vehicle, "make": make, "model": model}, previous)
        row = add_vehicle_features(pd.DataFrame([record]))
        X = model_frame(row, self.encoders)
        record = row.iloc[0].to_dict()

        probability = float(self.fail_model.predict_proba(X)[0, 1])
        areas = []
        for area, model in self.area_models.items():
            areas.append({
                "area": area,
                "label": AREAS[area]["label"],
                "probability": round(float(model.predict_proba(X)[0, 1]), 3),
                "typical": round(self.area_rates[area], 3),
                "manual_section": AREAS[area]["manual_section"],
            })
        areas.sort(key=lambda item: item["probability"], reverse=True)

        return {
            "fail_probability": round(probability, 3),
            "risk_band": self._band(probability),
            "average_fail_rate": round(self.encoders["prior"], 3),
            "problem_areas": areas,
            "factors": self._factors(X, record),
            "used_previous_test": bool(previous),
            "notes": self._notes(record, previous),
            "model_version": self.info["version"],
        }

"""Add the engine size per make and model to the stored encoders, and write the list of known names.

The cleaning step of the notebook filled a missing engine size with the median of the same
make and model in the training month. The API needs the same table to fill the value the same
way when a request leaves the engine size out. This script computes it from the cleaned
training month with the function the notebook's encoder fitting uses, and stores it in the
model bundle. The model itself is not changed.

It also writes vehicle_names.json: every make the model knows with its models (pairs with at
least 50 tests), which the web page offers as suggestions so that names are spelled as in the data.
"""

import sys
from pathlib import Path

import json

import joblib
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

from app.model.features import engine_medians  # noqa: E402

BUNDLE = ROOT / "backend" / "artifacts" / "mot_model.joblib"
TESTS = ROOT / "data" / "processed" / "tests_202504_clean.parquet"


def main():
    tests = pd.read_parquet(TESTS, columns=["make", "model", "cylinder_capacity"])
    bundle = joblib.load(BUNDLE)
    bundle["encoders"]["engine_by_model"] = engine_medians(tests)
    joblib.dump(bundle, BUNDLE, compress=3)

    known = bundle["encoders"]["categories"]
    pairs = tests[tests["make"].isin(known["make"]) & tests["model"].isin(known["model"])].groupby(["make", "model"]).size()
    pairs = pairs[pairs >= 50].sort_values(ascending=False)
    names = {}
    for (make, model), _ in pairs.items():
        names.setdefault(str(make), []).append(str(model))          # most tested model first
    (BUNDLE.parent / "vehicle_names.json").write_text(json.dumps(dict(sorted(names.items())), ensure_ascii=False), encoding="utf-8")
    print(f"{len(names)} makes and {len(pairs):,} models written to vehicle_names.json")
    print(f"{len(bundle['encoders']['engine_by_model']):,} make and model pairs stored; overall median {bundle['encoders']['engine_median']:.0f} cc")


if __name__ == "__main__":
    main()

"""The estimate on its own: the form goes straight to the prediction endpoint."""

from datetime import date

import requests
import streamlit as st

import api
from components import AREA_NAMES, estimate_card

FUELS = ["Petrol", "Diesel", "Hybrid", "Electric", "Other"]


def render():
    st.title("Risk calculator")
    st.markdown("The estimate without the conversation. The details go straight to the prediction model; "
                "no language model is involved.")
    with st.form("calculator"):
        make = st.text_input("Make", "Volkswagen")
        model = st.text_input("Model", "Golf")
        fuel = st.segmented_control("Fuel", FUELS, default="Diesel", required=True)
        first_use = st.date_input("First registered", date(2016, 5, 1), min_value=date(1965, 1, 1), max_value=date.today())
        mileage = st.number_input("Mileage", 1, 499_999, 95_000, step=1_000)
        previous = st.segmented_control("Last MOT", ["Not known", "Passed", "Failed"], default="Not known", required=True)
        advisories = st.multiselect("Advisory notes at the last MOT (optional)", list(AREA_NAMES), format_func=AREA_NAMES.get)
        failed = st.multiselect("Failed on (optional)", list(AREA_NAMES), format_func=AREA_NAMES.get,
                                help="Used only when the last MOT was failed.")
        submitted = st.form_submit_button("Estimate the risk", type="primary")

    if submitted:
        vehicle = {"make": make, "model": model, "fuel": fuel, "first_use_date": first_use.isoformat(), "mileage": int(mileage)}
        payload = {"vehicle": vehicle}
        if previous != "Not known":
            payload["previous_test"] = {"result": "pass" if previous == "Passed" else "fail", "advisory_areas": advisories,
                                        "failed_areas": failed if previous == "Failed" else []}
        try:
            response = api.post("/predict", payload, timeout=30)
            st.session_state.calc_outcome = ({"vehicle": vehicle, "prediction": response.json()}
                                             if response.status_code == 200 else {"error": api.failure_message(response)})
        except requests.exceptions.RequestException:
            st.session_state.calc_outcome = {"error": api.OFFLINE}

    outcome = st.session_state.get("calc_outcome")
    if not outcome:
        return
    if "error" in outcome:
        st.markdown(outcome["error"])
        return
    estimate_card(outcome["prediction"], outcome["vehicle"])
    if outcome["prediction"]["used_previous_test"]:
        st.caption("The last MOT was used in this estimate.")

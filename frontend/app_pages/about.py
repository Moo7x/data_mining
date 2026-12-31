"""What the estimate is, where the rules come from, and what the service does not do."""

import streamlit as st

import api


def render():
    st.title("About this service")
    st.markdown("MOT Advisor helps you prepare a car for the MOT test in Great Britain. It was built as a university "
                "project and is not an official DVSA service.")
    health, info = api.service_status()

    st.subheader("The estimate")
    if info:
        metrics = info["test_metrics"]
        st.markdown(
            f"The chance of not passing comes from a model trained on {info['training_rows']:,} MOT tests from April 2025 "
            f"and checked on {info['test_rows']:,} tests from October 2025. On those later tests, about "
            f"{round(metrics['average_fail_rate'] * 100)} in 100 cars did not pass at the first attempt.")
        first, second, third = st.columns(3)
        first.metric("ROC AUC on later tests", f"{metrics['roc_auc']:.2f}", border=True,
                     help="0.5 is guessing and 1.0 is perfect. 0.71 separates groups of cars well and single cars only roughly.")
        # shares observed on the October 2025 tests (notebook, section 16)
        second.metric("Low band: failed", "10 in 100", border=True)
        third.metric("High band: failed", "49 in 100", border=True)
    st.markdown("The model knows the kind of car, its age and mileage, and the last MOT if you give it. It does not know "
                "the condition of your car today. Read the figure as how cars like yours have done, and never as a result.")

    st.subheader("The rules")
    st.markdown("What the tester checks is quoted from the "
                "[MOT inspection manual for cars](https://www.gov.uk/guidance/mot-inspection-manual-for-private-passenger-and-light-commercial-vehicles), "
                "the [Getting an MOT](https://www.gov.uk/getting-an-mot) guide and "
                "[Car parts checked at an MOT](https://www.gov.uk/government/publications/car-parts-checked-at-an-mot), "
                "as published on GOV.UK. Each statement names its section, and the wording is checked against that section "
                "before it is shown. When the documents do not cover a question, the service says so.")

    st.subheader("Your information")
    st.markdown("Messages and saved cases are stored so that checklists can be opened again. Registration numbers, email "
                "addresses and phone numbers are removed from messages before they are stored or sent to the language "
                "model. Saved cases are visible to everyone who uses this installation, so do not enter anything private.")

    st.subheader("Data and licence")
    st.markdown("Estimates use the DVSA anonymised MOT test data. The data and the documents are published under the "
                "Open Government Licence v3.0.")
    if health:
        st.caption(f"Service online. {health['knowledge_base_chunks']} sections of the documents are indexed. "
                   f"Database {health['database']}. Model version {health['model_version']}.")

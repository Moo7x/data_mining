"""Cases the advisor saved: a table, and a side panel with the checklist of the selected case."""

import pandas as pd
import requests
import streamlit as st

import api
from components import downloads, estimate_card, sources_list


@st.dialog("Saved case", position="right", width=640, icon=":material/assignment:")
def case_panel(case_id):
    try:
        case = api.get(f"/cases/{case_id}").json()
    except requests.exceptions.RequestException:
        st.markdown(api.OFFLINE)
        return
    st.caption(f"Case {case_id}, saved {pd.to_datetime(case['created_at']):%d %B %Y}")
    estimate_card(case["prediction"], case["vehicle"], stacked=True)
    st.markdown("**Checklist**")
    for index, item in enumerate(case["checklist"]):
        st.checkbox(item["text"] + (f" :gray-badge[{item['source']}]" if item.get("source") else ""),
                    key=f"check-{case_id}-{index}")
    downloads([{"type": "checklist_pdf", "case_id": case_id, "url": case.get("report")},
               {"type": "calendar_reminder", "case_id": case_id, "url": (case.get("reminder") or {}).get("url"),
                "remind_on": (case.get("reminder") or {}).get("remind_on")}], key="case")
    sources_list(case.get("sources", []))


def open_selected():
    """Runs when a row is selected; a cleared selection opens nothing."""
    rows = st.session_state.cases_table.selection.rows
    if rows:
        case_panel(st.session_state.case_ids[rows[0]])


def render():
    st.title("Saved cases")
    try:
        saved = api.get("/cases").json()
    except requests.exceptions.RequestException:
        st.markdown(api.OFFLINE)
        return
    if not saved:
        st.markdown("Nothing saved yet. Ask the advisor about a car and the case appears here with its checklist.")
        return
    table = pd.DataFrame([{
        "Car": f"{case['vehicle']['make']} {case['vehicle']['model']}".title(),
        "Chance of failing": round(case["prediction"]["fail_probability"] * 100),
        "Band": case["prediction"]["risk_band"].capitalize(),
        "Saved": pd.to_datetime(case["created_at"]).strftime("%d %b %Y, %H:%M"),
        "Checklist PDF": "Yes" if case.get("report") else "",
        "Reminder": pd.to_datetime(case["reminder"]["remind_on"]).strftime("%d %b %Y") if case.get("reminder") else "",
    } for case in saved])
    st.session_state.case_ids = [case["case_id"] for case in saved]
    st.caption("Most recent first. Select a row to open the case.")
    st.dataframe(table, hide_index=True, key="cases_table", selection_mode="single-row",
                 on_select=open_selected,
                 column_config={"Chance of failing": st.column_config.ProgressColumn(min_value=0, max_value=100,
                                                                                    format="%d in 100")})

"""Questions about the rules, answered only from the MOT documents."""

import requests
import streamlit as st

import api
from components import sources_list, with_citation_badges

EXAMPLES = ["What is the minimum tyre tread depth?", "Is a cracked windscreen a fail?",
            "How early can I get an MOT before it runs out?"]
COVERS = ("The MOT documents do not answer this. They cover what is tested and how defects are graded, "
          "fees, retests, appeals and exemptions. For advice about a particular car, use the Advisor.")


def ask(question):
    try:
        response = api.post("/ask", {"question": question})
        outcome = {"result": response.json()} if response.status_code == 200 else {"error": api.failure_message(response)}
    except requests.exceptions.ConnectionError:
        outcome = {"error": api.OFFLINE}
    except requests.exceptions.RequestException:
        outcome = {"error": api.TIMED_OUT}
    st.session_state.ask_outcome = {"question": question, **outcome}


def render():
    st.title("Ask what the rules say")
    st.markdown("Answers come only from the MOT inspection manual and GOV.UK guidance, and name the section they rely on.")
    with st.form("question", border=False):
        question = st.text_input("Your question", placeholder="For example: what is the minimum tyre tread depth?")
        asked = st.form_submit_button("Ask", type="primary")
    picked = st.pills("Or try one of these", EXAMPLES, key="ask_example")

    to_ask = question.strip() if asked and question.strip() else None
    if picked and st.session_state.get("asked_example") != picked:
        st.session_state.asked_example = picked
        to_ask = picked
    if to_ask:
        with st.spinner("Searching the manual"):
            ask(to_ask)

    outcome = st.session_state.get("ask_outcome")
    if not outcome:
        return
    with st.container(border=True):
        st.caption(outcome["question"])
        if "error" in outcome:
            st.markdown(outcome["error"])
            st.button("Try again", icon=":material/refresh:", on_click=ask, args=(outcome["question"],))
        elif outcome["result"]["answered"]:
            st.markdown(with_citation_badges(outcome["result"]["answer"]))
            sources_list(outcome["result"]["sources"], expanded=True)
        else:
            st.markdown(COVERS)

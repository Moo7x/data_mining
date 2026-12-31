"""The advisor: a conversation with the agent. Each reply shows the steps it took, the
answer with its citations, the estimate, the files it created and the sources."""

import time
import uuid
from datetime import date, timedelta

import streamlit as st

import api
from components import AREA_NAMES, downloads, estimate_card, sources_list, with_citation_badges

FUELS = ["Petrol", "Diesel", "Hybrid", "Electric", "Other"]
SUGGESTIONS = {
    "Estimate a 2016 diesel Golf": "I have a 2016 Volkswagen Golf diesel, first registered in May 2016, with 95,000 miles. "
                                   "How likely is it to fail and what should I look at?",
    "Checklist and reminder for a Yaris": "Toyota Yaris petrol, first registered June 2016, 61,000 miles, MOT on 10 February 2027. "
                                          "Make me a printable checklist and remind me a week before.",
    "Is the retest free?": "Is the retest free if I leave the car at the garage to be repaired?",
}
CHECKS = {
    "citations_valid": "Every citation points to a passage that was retrieved",
    "numbers_match_model": "Every risk figure matches the model's output",
    "no_pass_promise": "No promise that the car will pass or fail",
    "answer_verified": "The wording was checked against the cited passages",
}


@st.dialog("Your car", icon=":material/directions_car:")
def car_form():
    """Structured entry for the car. The details are sent to the advisor as an ordinary message."""
    with st.form("car", border=False):
        make = st.text_input("Make", "Ford")
        model = st.text_input("Model", "Fiesta")
        fuel = st.segmented_control("Fuel", FUELS, default="Petrol", required=True)
        first_use = st.date_input("First registered", date(2014, 3, 1), min_value=date(1965, 1, 1), max_value=date.today())
        mileage = st.number_input("Mileage", min_value=1, max_value=499_999, value=82_000, step=1_000)
        test_date = st.date_input("MOT date", date.today() + timedelta(days=30))
        previous = st.segmented_control("Last MOT", ["Not known", "Passed", "Failed"], default="Not known", required=True)
        advisories = st.multiselect("Advisory notes at the last MOT (optional)", list(AREA_NAMES), format_func=AREA_NAMES.get)
        failed = st.multiselect("Failed on (optional)", list(AREA_NAMES), format_func=AREA_NAMES.get,
                                help="Used only when the last MOT was failed.")
        want_pdf = st.checkbox("Make a checklist I can print", True)
        want_reminder = st.checkbox("Remind me a week before the test", False)
        submitted = st.form_submit_button("Get advice", type="primary")
    if not submitted:
        return
    parts = [f"My car is a {make} {model}, {fuel.lower()}, first registered on {first_use:%d %B %Y}, with {mileage:,} miles.",
             f"The MOT is on {test_date:%d %B %Y}."]
    if previous != "Not known":
        parts.append(f"It {previous.lower()} its last MOT.")
    if advisories:
        parts.append("It had advisory notes on " + ", ".join(advisories) + ".")
    if failed and previous == "Failed":
        parts.append("It failed on " + ", ".join(failed) + ".")
    parts.append("How likely is it to fail and what should I check?")
    if want_pdf:
        parts.append("Please create a checklist PDF.")
    if want_reminder:
        parts.append("Remind me a week before the test.")
    st.session_state.pending = " ".join(parts)
    st.rerun()


def new_conversation():
    st.session_state.messages = []
    st.session_state.pop("session_id", None)


def retry(message_id):
    """Send the question again and drop the failed attempt from the page."""
    messages = st.session_state.messages
    index = next(i for i, message in enumerate(messages) if message["id"] == message_id)
    st.session_state.pending = messages[index - 1]["content"]
    del messages[index - 1:index + 1]


def summary(steps, seconds, reply):
    if reply and reply.get("blocked"):
        return "Stopped by the input checks"
    count = f"{len(steps)} step{'s' if len(steps) != 1 else ''}"
    return f"Worked for {seconds} seconds, {count}" if steps else f"Answered in {seconds} seconds"


def show_reply(message):
    reply, steps = message.get("reply"), message.get("steps", [])
    if message.get("error"):
        st.markdown(message["error"])
        st.button("Try again", icon=":material/refresh:", key=f"retry-{message['id']}", on_click=retry, args=(message["id"],))
        return
    if steps or reply.get("blocked"):
        with st.status(summary(steps, message["seconds"], reply), type="compact", state="complete"):
            for label in steps:
                st.status(label, type="step", state="complete")
            checks = reply.get("checks", {})
            if reply.get("blocked"):
                st.caption("The message was stopped before it reached the language model.")
            for key, label in CHECKS.items():
                if key in checks:
                    mark = ":green[:material/check:]" if checks[key] else ":orange[:material/priority_high:]"
                    st.markdown(f"{mark} {label}")
            if checks.get("fallback_used"):
                st.markdown(":orange[:material/priority_high:] The wording failed a check, so a standard summary is shown")
            if checks.get("checklist_items_removed"):
                st.caption(f"{checks['checklist_items_removed']} checklist item(s) were removed because their passage did not support them.")
    st.markdown(with_citation_badges(reply["answer"]))
    if reply.get("prediction"):
        estimate_card(reply["prediction"], reply.get("vehicle"))
    downloads(reply.get("actions", []), key=message["id"])
    sources_list(reply.get("sources", []))


def answer(prompt):
    """Send the message and show each step of the agent as it happens."""
    messages = st.session_state.messages
    messages.append({"id": uuid.uuid4().hex, "role": "user", "content": prompt})
    with st.chat_message("user", avatar=":material/person:"):
        st.markdown(prompt)
    steps, reply, error, started = [], None, None, time.time()
    with st.chat_message("assistant", avatar=":material/fact_check:"):
        thinking = st.status(":shimmer[Working on it]", type="compact", expanded=True)
        running = None
        for event in api.agent_events(prompt, st.session_state.get("session_id")):
            if event["type"] == "step":
                if running:
                    running.update(state="complete")
                running = thinking.status(event["label"], type="step")
                steps.append(event["label"])
            elif event["type"] == "result":
                reply = event["data"]
            else:
                error = event["detail"]
        if running:
            running.update(state="complete")
        if reply is None and error is None:
            error = api.TIMED_OUT
        thinking.update(label="Done" if reply else "Could not finish", state="complete" if reply else "error", expanded=False)
    if reply:
        st.session_state.session_id = reply["session_id"]
    messages.append({"id": uuid.uuid4().hex, "role": "assistant", "reply": reply, "error": error, "steps": steps,
                     "seconds": round(time.time() - started)})


def render():
    messages = st.session_state.setdefault("messages", [])
    prompt = st.chat_input("Describe your car, or ask about the MOT test", submit_mode="disable")
    prompt = st.session_state.pop("pending", None) or prompt

    if not messages:
        st.title("What do you want to know before your MOT?")
        st.markdown("Tell the advisor about your car and it estimates how likely the car is to fail, looks up what the "
                    "tester checks in the areas that matter for it, and can make a checklist and a reminder.")
        start = st.empty()
        with start.container():
            picked = st.pills("Examples", list(SUGGESTIONS), label_visibility="collapsed")
            st.button("Enter the car in a form", icon=":material/edit_note:", on_click=car_form)
            st.caption("The estimate comes from past MOT results of similar cars. It is not an inspection of your car.")
        if picked:
            prompt = SUGGESTIONS[picked]
        if prompt:
            start.empty()
    else:
        with st.container(horizontal=True):
            st.button("New conversation", icon=":material/add_comment:", type="tertiary", on_click=new_conversation)
            st.button("Enter a car in a form", icon=":material/edit_note:", type="tertiary", on_click=car_form)

    for message in messages:
        avatar = ":material/person:" if message["role"] == "user" else ":material/fact_check:"
        with st.chat_message(message["role"], avatar=avatar):
            if message["role"] == "user":
                st.markdown(message["content"])
            else:
                show_reply(message)

    if prompt:
        answer(prompt)
        st.rerun()

import os
from datetime import date, timedelta

import pandas as pd
import requests
import streamlit as st

import ui

API_URL = os.getenv("API_URL", "http://127.0.0.1:8000").rstrip("/")
AREAS = {"lamps": "Lamps and electrics", "suspension": "Suspension", "tyres": "Tyres", "brakes": "Brakes",
         "visibility": "Windscreen, wipers, washers", "body": "Body and structure",
         "emissions": "Emissions and leaks", "steering": "Steering"}
FUELS = ["Petrol", "Diesel", "Hybrid", "Electric", "Other"]
OFFLINE = "The service is not answering. Start it with `docker compose up -d`, wait half a minute and reload this page."
EXAMPLE_REQUESTS = {
    "Estimate a 2016 diesel Golf": "I have a 2016 Volkswagen Golf diesel, first registered in May 2016, with 95,000 miles. "
                                   "How likely is it to fail and what should I look at?",
    "Checklist and reminder for a Yaris": "Toyota Yaris petrol, first registered June 2016, 61,000 miles, MOT on 10 February 2027. "
                                          "Make me a printable checklist and remind me a week before.",
    "Is the retest free?": "Is the retest free if I leave the car at the garage to be repaired?",
}
EXAMPLE_QUESTIONS = ["What is the minimum tyre tread depth?", "Is a cracked windscreen a fail?",
                     "How early can I get an MOT before it runs out?"]

st.set_page_config(page_title="MOT Advisor", page_icon=":material/directions_car:", layout="wide")


def html(block):
    if block:
        st.markdown(block, unsafe_allow_html=True)


def api_get(path, **kwargs):
    return requests.get(f"{API_URL}{path}", timeout=30, **kwargs)


def api_post(path, payload, timeout=180):
    return requests.post(f"{API_URL}{path}", json=payload, timeout=timeout)


def failure_message(response):
    """The API's own explanation when it has one (rate limit, model unavailable), otherwise the status."""
    try:
        detail = response.json().get("detail")
    except ValueError:
        detail = None
    if isinstance(detail, list) and detail:
        field = ".".join(str(part) for part in detail[0].get("loc", [])[1:])
        return f"The input was not accepted ({field}): {detail[0].get('msg', '')}"
    return detail if isinstance(detail, str) else f"The request could not be completed (HTTP {response.status_code})."


@st.cache_data(ttl=30)
def service_status():
    try:
        return api_get("/health").json(), api_get("/model-info").json()
    except requests.exceptions.RequestException:
        return None, None


@st.cache_data(show_spinner=False)
def fetch_file(url):
    response = api_get(url)
    return response.content if response.ok else None


def show_prediction(prediction, vehicle=None, stacked=False):
    """The estimate as a card. Side by side where there is room, stacked in a narrow column."""
    with st.container(border=True):
        html(ui.plate(vehicle))
        left, right = (st.container(), st.container()) if stacked else st.columns([1, 1], gap="large")
        with left:
            html(ui.risk_scale(prediction))
            html(ui.factors(prediction))
        with right:
            html('<div class="mot-h">Where it is most likely to fail</div>')
            html(ui.area_bars(prediction))


def show_sources(sources, expanded=False):
    if sources:
        with st.expander(f"Sources ({len(sources)})", expanded=expanded):
            html(ui.source_rows(sources))


def show_actions(actions, key):
    files = [a for a in actions if a["type"] != "case_saved" and a.get("url")]
    saved = next((a for a in actions if a["type"] == "case_saved"), None)
    if not files and not saved:
        return
    columns = st.columns([1.2, 1.5, 2.3])
    for column, action in zip(columns, files):
        content = fetch_file(action["url"])
        if not content:
            continue
        if action["type"] == "checklist_pdf":
            column.download_button("Download checklist", content, file_name=f"{action['case_id']}.pdf",
                                   mime="application/pdf", icon=":material/picture_as_pdf:", type="primary", use_container_width=True,
                                   key=f"pdf-{key}-{action['case_id']}")
        else:
            label = "Add reminder"
            if action.get("remind_on"):
                label += f" for {pd.to_datetime(action['remind_on']):%d %b}".replace(" 0", " ")
            column.download_button(label, content, file_name=f"{action['case_id']}.ics", mime="text/calendar",
                                   icon=":material/event:", use_container_width=True, key=f"ics-{key}-{action['case_id']}")
    if saved:
        columns[-1].caption(f"Saved as case {saved['case_id']}. It is listed under Saved cases.")


def show_reply(reply, key):
    st.markdown(reply["answer"])
    if reply.get("prediction"):
        show_prediction(reply["prediction"], reply.get("vehicle"))
    show_actions(reply.get("actions", []), key)
    show_sources(reply.get("sources", []))
    if reply.get("tools_used") or reply.get("blocked"):
        with st.expander("How this answer was produced"):
            if reply.get("blocked"):
                st.write("The request was stopped by the input checks before it reached the language model.")
            html(ui.trace(reply.get("tools_used", [])))
            html(ui.check_rows(reply.get("checks", {})))
            flags = reply.get("checks", {}).get("input_flags")
            if flags:
                st.caption("Input checks: " + ", ".join(flag.replace("_", " ") for flag in flags))


def send_to_agent(message):
    st.session_state.messages.append({"role": "user", "content": message})
    with st.chat_message("user", avatar=":material/person:"):
        st.write(message)
    with st.chat_message("assistant", avatar=":material/build:"):
        try:
            with st.spinner("Estimating the risk and looking up the manual. This takes about ten seconds."):
                response = api_post("/agent", {"message": message, "session_id": st.session_state.get("session_id")})
            if response.status_code == 200:
                reply = response.json()
                st.session_state.session_id = reply["session_id"]
            else:
                reply = {"error": failure_message(response)}
        except requests.exceptions.ConnectionError:
            reply = {"error": OFFLINE}
        except requests.exceptions.RequestException:
            reply = {"error": "The request took too long. Send it again."}
    st.session_state.messages.append({"role": "assistant", "content": reply})


def car_form():
    """Structured entry for the car; the result is sent to the agent as a normal message."""
    with st.form("car"):
        st.subheader("Your car")
        make = st.text_input("Make", "Ford")
        model = st.text_input("Model", "Fiesta")
        fuel = st.selectbox("Fuel", FUELS)
        first_use = st.date_input("First registered", date(2014, 3, 1), min_value=date(1965, 1, 1), max_value=date.today())
        mileage = st.number_input("Mileage", min_value=1, max_value=499_999, value=82_000, step=1_000)
        test_date = st.date_input("MOT date", date.today() + timedelta(days=30))
        postcode = st.text_input("Test centre postcode area", "", max_chars=2, placeholder="Optional, for example M or SW")
        st.markdown("**Last MOT**")
        previous = st.selectbox("Result", ["Not known", "Passed", "Failed"])
        advisories = st.multiselect("Advisory notes on", list(AREAS), format_func=AREAS.get)
        failed = st.multiselect("Failed on", list(AREAS), format_func=AREAS.get,
                                help="Only used when the result is Failed.")
        want_pdf = st.checkbox("Make a checklist PDF", True)
        want_reminder = st.checkbox("Remind me a week before", False)
        submitted = st.form_submit_button("Get advice", type="primary", use_container_width=True)
    if not submitted:
        return None

    parts = [f"My car is a {make} {model}, {fuel.lower()}, first registered on {first_use:%d %B %Y}, with {mileage:,} miles.",
             f"The MOT is on {test_date:%d %B %Y}."]
    if postcode:
        parts.append(f"The test centre is in postcode area {postcode.upper()}.")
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
    return " ".join(parts)


html(ui.CSS)
health, info = service_status()
html(ui.header(health))
if not health:
    st.error(OFFLINE)

with st.sidebar:
    form_message = car_form()
    if info:
        with st.expander("About the estimate"):
            st.write(f"The estimate comes from a model trained on {info['training_rows']:,} MOT tests from April 2025 "
                     f"and checked on tests from October 2025 (ROC AUC {info['test_metrics']['roc_auc']:.2f}). "
                     f"On average {info['test_metrics']['average_fail_rate']:.0%} of cars do not pass at the first attempt.")
            st.write("It describes cars like yours. It is not an inspection of your car.")

advisor, ask, calculator, cases = st.tabs(["Advisor", "Ask the manual", "Risk calculator", "Saved cases"])

with advisor:
    st.session_state.setdefault("messages", [])
    if not st.session_state.messages:
        st.markdown("#### Describe your car, or ask about the test")
        st.caption("Fill in the form on the left, type below, or start from one of these.")
        for column, (label, example) in zip(st.columns(3), EXAMPLE_REQUESTS.items()):
            if column.button(label, key=f"example-{label}", use_container_width=True, help=example):
                st.session_state.pending = example
                st.rerun()
    else:
        if st.button("Start a new conversation", icon=":material/refresh:"):
            st.session_state.messages = []
            st.session_state.pop("session_id", None)
            st.rerun()
    for index, message in enumerate(st.session_state.messages):
        if message["role"] == "user":
            with st.chat_message("user", avatar=":material/person:"):
                st.write(message["content"])
        else:
            with st.chat_message("assistant", avatar=":material/build:"):
                if "error" in message["content"]:
                    st.error(message["content"]["error"])
                else:
                    show_reply(message["content"], key=index)
    typed = st.chat_input("For example: my 2015 diesel Golf, first registered June 2015, has 95,000 miles. What should I check?")
    message = form_message or st.session_state.pop("pending", None) or typed
    if message:
        send_to_agent(message)
        st.rerun()

with ask:
    st.markdown("#### Ask what the rules say")
    st.caption("Answers come only from the MOT inspection manual and GOV.UK guidance, with the sections cited. "
               "If the documents do not cover a question, you are told so.")
    with st.form("ask", border=False):
        box, button = st.columns([5, 1], vertical_alignment="bottom")
        question = box.text_input("Your question", placeholder=EXAMPLE_QUESTIONS[0])
        asked = button.form_submit_button("Ask", type="primary", use_container_width=True)
    picked = st.pills("Or try one of these", EXAMPLE_QUESTIONS, key="ask_example")
    to_ask = question.strip() if asked and question.strip() else None
    if picked and st.session_state.get("asked_example") != picked:
        st.session_state.asked_example = picked
        to_ask = picked
    if to_ask:
        try:
            with st.spinner("Searching the manual..."):
                response = api_post("/ask", {"question": to_ask})
            st.session_state.ask_outcome = ({"question": to_ask, "result": response.json()} if response.status_code == 200
                                    else {"question": to_ask, "error": failure_message(response)})
        except requests.exceptions.RequestException:
            st.session_state.ask_outcome = {"question": to_ask, "error": OFFLINE}
    if st.session_state.get("ask_outcome"):
        outcome = st.session_state.ask_outcome
        with st.container(border=True):
            st.caption(outcome["question"])
            if "error" in outcome:
                st.error(outcome["error"])
            elif outcome["result"]["answered"]:
                st.markdown(outcome["result"]["answer"])
                show_sources(outcome["result"]["sources"], expanded=True)
            else:
                st.info("The MOT documents do not answer this. They cover what is tested, defect categories, "
                        "fees, retests, appeals and exemptions.")

with calculator:
    st.markdown("#### Estimate without the chat")
    st.caption("Sends the details straight to the prediction model. No language model is involved.")
    inputs, result = st.columns([1, 1.5], gap="large")
    with inputs, st.form("calculator"):
        calc_make = st.text_input("Make", "Volkswagen")
        calc_model = st.text_input("Model", "Golf")
        calc_fuel = st.selectbox("Fuel", FUELS, index=1)
        calc_first = st.date_input("First registered", date(2016, 5, 1), min_value=date(1965, 1, 1), max_value=date.today())
        calc_mileage = st.number_input("Mileage", 1, 499_999, 95_000, step=1_000)
        calc_previous = st.selectbox("Last MOT", ["Not known", "Passed", "Failed"])
        calc_advisories = st.multiselect("Advisory notes at the last MOT", list(AREAS), format_func=AREAS.get)
        calc_failed = st.multiselect("Failed on", list(AREAS), format_func=AREAS.get, help="Only used when the last MOT was failed.")
        if st.form_submit_button("Estimate the risk", type="primary", use_container_width=True):
            vehicle = {"make": calc_make, "model": calc_model, "fuel": calc_fuel,
                       "first_use_date": calc_first.isoformat(), "mileage": int(calc_mileage)}
            payload = {"vehicle": vehicle}
            if calc_previous != "Not known":
                payload["previous_test"] = {"result": "pass" if calc_previous == "Passed" else "fail",
                                            "advisory_areas": calc_advisories,
                                            "failed_areas": calc_failed if calc_previous == "Failed" else []}
            try:
                response = api_post("/predict", payload, timeout=30)
                st.session_state.calc_outcome = ({"vehicle": vehicle, "prediction": response.json()} if response.status_code == 200
                                         else {"error": failure_message(response)})
            except requests.exceptions.RequestException:
                st.session_state.calc_outcome = {"error": OFFLINE}
    with result:
        outcome = st.session_state.get("calc_outcome")
        if not outcome:
            st.info("Enter the car on the left and press Estimate the risk. The result appears here.")
        elif "error" in outcome:
            st.error(outcome["error"])
        else:
            show_prediction(outcome["prediction"], outcome["vehicle"], stacked=True)
            if outcome["prediction"]["used_previous_test"]:
                st.caption("The last MOT was used in this estimate.")

with cases:
    st.markdown("#### Saved cases")
    try:
        saved = api_get("/cases").json()
    except requests.exceptions.RequestException:
        saved = None
        st.error(OFFLINE)
    if saved == []:
        st.info("Nothing saved yet. Ask the advisor about a car and the case appears here with its checklist.")
    elif saved:
        table = pd.DataFrame([{
            "Case": case["case_id"],
            "Saved": pd.to_datetime(case["created_at"]).strftime("%d %b %Y, %H:%M"),
            "Car": f"{case['vehicle']['make']} {case['vehicle']['model']}".title(),
            "Mileage": f"{case['vehicle']['mileage']:,}",
            "Chance of failing": round(case["prediction"]["fail_probability"] * 100),
            "Band": case["prediction"]["risk_band"],
            "PDF": "yes" if case.get("report") else "",
            "Reminder": (case.get("reminder") or {}).get("remind_on", ""),
        } for case in saved])
        st.caption("Most recent first. Select a row to open the case.")
        event = st.dataframe(
            table, hide_index=True, use_container_width=True, height=min(38 * len(table) + 40, 320),
            on_select="rerun", selection_mode="single-row", key="cases_table",
            column_config={"Chance of failing": st.column_config.ProgressColumn(min_value=0, max_value=70, format="%d%%")})
        chosen = saved[event.selection.rows[0]]["case_id"] if event.selection.rows else saved[0]["case_id"]
        detail = api_get(f"/cases/{chosen}").json()
        st.markdown(f"##### Case {chosen}")
        show_prediction(detail["prediction"], detail["vehicle"])
        st.markdown("**Checklist**")
        for index, item in enumerate(detail["checklist"]):
            st.checkbox(item["text"] + (f"  `{item['source']}`" if item.get("source") else ""), key=f"{chosen}-{index}")
        show_actions([{"type": "checklist_pdf", "case_id": chosen, "url": detail.get("report")},
                      {"type": "calendar_reminder", "case_id": chosen, "url": (detail.get("reminder") or {}).get("url"),
                       "remind_on": (detail.get("reminder") or {}).get("remind_on")}], key="case")
        show_sources(detail.get("sources", []))

html('<div class="mot-note">Estimates use DVSA anonymised MOT test data. Rules are quoted from the MOT inspection manual '
     'and GOV.UK guidance (Open Government Licence v3.0). A student project, not an official DVSA service.</div>')

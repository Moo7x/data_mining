import os
from datetime import date, timedelta

import altair as alt
import pandas as pd
import requests
import streamlit as st

API_URL = os.getenv("API_URL", "http://127.0.0.1:8000").rstrip("/")
AREAS = {"lamps": "Lamps and electrics", "suspension": "Suspension", "tyres": "Tyres", "brakes": "Brakes",
         "visibility": "Windscreen, wipers, washers", "body": "Body and structure",
         "emissions": "Emissions and leaks", "steering": "Steering"}
BAND_COLOUR = {"low": "green", "medium": "orange", "high": "red"}
ACTION_LABEL = {"case_saved": "Case saved", "checklist_pdf": "Checklist PDF", "calendar_reminder": "Calendar reminder"}
OFFLINE = "Cannot reach the API. Is the backend running?"

st.set_page_config(page_title="MOT Advisor", page_icon="🚗", layout="wide")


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
    return detail if isinstance(detail, str) else f"The request could not be completed (HTTP {response.status_code})."


@st.cache_data(ttl=60)
def service_status():
    try:
        return api_get("/health").json(), api_get("/model-info").json()
    except requests.exceptions.RequestException:
        return None, None


@st.cache_data(show_spinner=False)
def fetch_file(url):
    response = api_get(url)
    return response.content if response.ok else None


def show_prediction(prediction):
    left, right = st.columns([1, 2])
    with left:
        band = prediction["risk_band"]
        st.metric("Chance of failing", f"{prediction['fail_probability']:.0%}",
                  delta=f"{(prediction['fail_probability'] - prediction['average_fail_rate']) * 100:+.0f} points vs average",
                  delta_color="inverse")
        st.markdown(f"Risk band: :{BAND_COLOUR[band]}[**{band.upper()}**]")
        if prediction["factors"]:
            st.caption("Main factors: " + "; ".join(f"{f['description']} ({f['effect']} the risk)" for f in prediction["factors"]))
    with right:
        areas = pd.DataFrame(prediction["problem_areas"])
        order = areas.sort_values("probability", ascending=False)["label"].tolist()
        long = areas.melt(id_vars="label", value_vars=["probability", "typical"], var_name="series", value_name="share")
        long["series"] = long["series"].map({"probability": "This car", "typical": "All cars"})
        long["percent"] = long["share"] * 100
        chart = alt.Chart(long).mark_bar().encode(
            y=alt.Y("label:N", sort=order, title=None, axis=alt.Axis(labelLimit=260)),
            x=alt.X("percent:Q", title="Chance of failing on this area (%)"),
            yOffset=alt.YOffset("series:N", sort=["This car", "All cars"]),
            color=alt.Color("series:N", title=None, sort=["This car", "All cars"],
                            scale=alt.Scale(range=["#d9534f", "#9aa5b1"]), legend=alt.Legend(orient="bottom")),
            tooltip=["label", "series", alt.Tooltip("percent:Q", format=".0f")],
        ).properties(height=300)
        st.altair_chart(chart, use_container_width=True)


def show_sources(sources):
    if not sources:
        return
    with st.expander(f"Sources ({len(sources)})"):
        for source in sources:
            label = source.get("id") or source.get("number")
            st.markdown(f"**[{label}]** {source['title']} — [{source['section']}]({source['url']})")


def show_actions(actions):
    if not actions:
        return
    columns = st.columns(len(actions))
    for column, action in zip(columns, actions):
        with column:
            if action["type"] == "case_saved":
                st.success(f"Saved as case {action['case_id']}")
            else:
                content = fetch_file(action["url"])
                extension, mime = (".pdf", "application/pdf") if action["type"] == "checklist_pdf" else (".ics", "text/calendar")
                if content:
                    st.download_button(f"Download {ACTION_LABEL[action['type']].lower()}", content,
                                       file_name=f"{action['case_id']}{extension}", mime=mime,
                                       key=f"{action['type']}-{action['case_id']}-{id(action)}")
                if action.get("remind_on"):
                    st.caption(f"Reminder set for {action['remind_on']}")


def show_reply(reply):
    st.write(reply["answer"])
    if reply.get("prediction"):
        show_prediction(reply["prediction"])
    show_actions(reply.get("actions", []))
    show_sources(reply.get("sources", []))
    if reply.get("tools_used") or reply.get("blocked"):
        with st.expander("How this answer was produced"):
            if reply.get("blocked"):
                st.write("The request was stopped by the input checks before reaching the model.")
            st.write("Tools called, in order: " + (" → ".join(reply["tools_used"]) or "none"))
            checks = reply.get("checks", {})
            labels = {"citations_valid": "Every citation refers to a retrieved passage",
                      "numbers_match_model": "Every percentage matches the model's output",
                      "no_pass_promise": "No promise that the car will pass or fail"}
            for key, label in labels.items():
                if key in checks:
                    st.write(("✅ " if checks[key] else "⚠️ ") + label)
            if checks.get("fallback_used"):
                st.write("⚠️ The model's wording failed a check, so a standard summary was shown instead.")
            if checks.get("input_flags"):
                st.write("Input flags: " + ", ".join(checks["input_flags"]))


def send_to_agent(message):
    st.session_state.messages.append({"role": "user", "content": message})
    with st.chat_message("user"):
        st.write(message)
    with st.chat_message("assistant"):
        try:
            with st.spinner("Working on it..."):
                response = api_post("/agent", {"message": message, "session_id": st.session_state.get("session_id")})
            if response.status_code == 200:
                reply = response.json()
                st.session_state.session_id = reply["session_id"]
                show_reply(reply)
            else:
                reply = {"answer": failure_message(response)}
                st.error(reply["answer"])
        except requests.exceptions.ConnectionError:
            reply = {"answer": OFFLINE}
            st.error(OFFLINE)
        except requests.exceptions.RequestException:
            reply = {"answer": "The request took too long. Please try again."}
            st.error(reply["answer"])
    st.session_state.messages.append({"role": "assistant", "content": reply})


def car_form():
    """Structured entry for the car; the result is sent to the agent as a normal message."""
    with st.form("car"):
        st.subheader("My car")
        make = st.text_input("Make", "Ford")
        model = st.text_input("Model", "Fiesta")
        fuel = st.selectbox("Fuel", ["Petrol", "Diesel", "Hybrid", "Electric", "Other"])
        first_use = st.date_input("First registered", date(2014, 3, 1), min_value=date(1965, 1, 1), max_value=date.today())
        mileage = st.number_input("Mileage", min_value=1, max_value=499_999, value=82_000, step=1_000)
        postcode = st.text_input("Test centre postcode area (optional)", "", max_chars=2, help="First letters, e.g. M or SW")
        test_date = st.date_input("MOT date", date.today() + timedelta(days=30))
        st.markdown("**Last MOT**")
        previous = st.selectbox("Result", ["Not known", "Passed", "Failed"])
        advisories = st.multiselect("Advisory notes on", list(AREAS), format_func=AREAS.get)
        failed = st.multiselect("Failed on", list(AREAS), format_func=AREAS.get) if previous == "Failed" else []
        want_pdf = st.checkbox("Create a checklist PDF", True)
        want_reminder = st.checkbox("Remind me a week before", False)
        submitted = st.form_submit_button("Get advice", type="primary")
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
    if failed:
        parts.append("It failed on " + ", ".join(failed) + ".")
    parts.append("How likely is it to fail and what should I check?")
    if want_pdf:
        parts.append("Please create a checklist PDF.")
    if want_reminder:
        parts.append("Remind me a week before the test.")
    return " ".join(parts)


health, info = service_status()
with st.sidebar:
    st.title("MOT Advisor")
    if health:
        st.caption(f"API online · {health['knowledge_base_chunks']} manual sections indexed · database {health['database']}")
        st.metric("Model test ROC AUC", f"{info['test_metrics']['roc_auc']:.3f}")
        st.caption(f"Trained on {info['training_rows']:,} MOT tests. Average failure rate {info['test_metrics']['average_fail_rate']:.0%}.")
    else:
        st.error(OFFLINE)
    form_message = car_form()

advisor, ask, calculator, cases = st.tabs(["Advisor", "Ask the manual", "Risk calculator", "Saved cases"])

with advisor:
    st.caption("Describe your car or ask about the MOT test. The estimate comes from past results of similar cars and is "
               "not an inspection of your car.")
    if "messages" not in st.session_state:
        st.session_state.messages = []
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            if message["role"] == "user":
                st.write(message["content"])
            else:
                show_reply(message["content"])
    typed = st.chat_input("For example: my 2015 diesel Golf has 95,000 miles, what should I check?")
    if form_message or typed:
        send_to_agent(form_message or typed)
        st.rerun()

with ask:
    st.caption("Answers come only from the MOT inspection manual and GOV.UK guidance, with the sections cited.")
    question = st.text_input("Question about the MOT", placeholder="What is the minimum tyre tread depth?")
    if st.button("Ask") and question:
        try:
            with st.spinner("Searching the manual..."):
                response = api_post("/ask", {"question": question})
            if response.status_code == 200:
                result = response.json()
                (st.write if result["answered"] else st.warning)(result["answer"])
                show_sources(result["sources"])
            else:
                st.error(failure_message(response))
        except requests.exceptions.ConnectionError:
            st.error(OFFLINE)

with calculator:
    st.caption("Calls the prediction endpoint directly, without the language model.")
    c1, c2, c3 = st.columns(3)
    calc_make = c1.text_input("Make", "Volkswagen", key="calc_make")
    calc_model = c2.text_input("Model", "Golf", key="calc_model")
    calc_fuel = c3.selectbox("Fuel", ["Petrol", "Diesel", "Hybrid", "Electric", "Other"], index=1, key="calc_fuel")
    calc_first = c1.date_input("First registered", date(2016, 5, 1), key="calc_first")
    calc_mileage = c2.number_input("Mileage", 1, 499_999, 95_000, step=1_000, key="calc_mileage")
    calc_previous = c3.selectbox("Last MOT", ["Not known", "Passed", "Failed"], key="calc_previous")
    calc_advisories = st.multiselect("Advisory notes at the last MOT", list(AREAS), format_func=AREAS.get, key="calc_adv")
    if st.button("Predict"):
        payload = {"vehicle": {"make": calc_make, "model": calc_model, "fuel": calc_fuel,
                               "first_use_date": calc_first.isoformat(), "mileage": int(calc_mileage)}}
        if calc_previous != "Not known":
            payload["previous_test"] = {"result": "pass" if calc_previous == "Passed" else "fail",
                                        "advisory_areas": calc_advisories}
        try:
            response = api_post("/predict", payload, timeout=30)
            if response.status_code == 422:
                st.error("The input was rejected: " + response.json()["detail"][0]["msg"])
            else:
                show_prediction(response.json())
        except requests.exceptions.ConnectionError:
            st.error(OFFLINE)

with cases:
    st.caption("Cases saved by the agent, most recent first.")
    try:
        saved = api_get("/cases").json()
        if not saved:
            st.info("No cases saved yet.")
        else:
            table = pd.DataFrame([{
                "Case": case["case_id"],
                "Saved": pd.to_datetime(case["created_at"]).strftime("%d %b %Y %H:%M"),
                "Car": f"{case['vehicle']['make']} {case['vehicle']['model']}",
                "Mileage": case["vehicle"]["mileage"],
                "Chance of failing": f"{case['prediction']['fail_probability']:.0%}",
                "Band": case["prediction"]["risk_band"],
                "PDF": "yes" if case.get("report") else "",
                "Reminder": (case.get("reminder") or {}).get("remind_on", ""),
            } for case in saved])
            st.dataframe(table, hide_index=True, use_container_width=True)
            chosen = st.selectbox("Open a case", [case["case_id"] for case in saved])
            detail = api_get(f"/cases/{chosen}").json()
            for item in detail["checklist"]:
                st.checkbox(item["text"] + (f"  [{item['source']}]" if item.get("source") else ""), key=f"{chosen}-{item['text'][:40]}")
            files = [a for a in ({"type": "checklist_pdf", "case_id": chosen, "url": detail.get("report")},
                                 {"type": "calendar_reminder", "case_id": chosen, "url": (detail.get("reminder") or {}).get("url")})
                     if a["url"]]
            show_actions(files)
    except requests.exceptions.ConnectionError:
        st.error(OFFLINE)

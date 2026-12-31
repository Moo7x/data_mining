"""Calls to the backend. The page talks to the application only through its REST API."""

import json
import os

import requests
import streamlit as st

API_URL = os.getenv("API_URL", "http://127.0.0.1:8000").rstrip("/")
OFFLINE = "The service is not answering. Start it with `docker compose up -d`, wait half a minute and reload this page."
TIMED_OUT = "The request took too long. Your message was kept; send it again."


def get(path, **kwargs):
    return requests.get(f"{API_URL}{path}", timeout=30, **kwargs)


def post(path, payload, timeout=180):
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


def agent_events(message, session_id):
    """Yield the agent's events as they arrive: step lines first, then the result or an error."""
    try:
        with requests.post(f"{API_URL}/agent/stream", json={"message": message, "session_id": session_id},
                           stream=True, timeout=240) as response:
            if response.status_code != 200:
                yield {"type": "error", "detail": failure_message(response)}
                return
            for line in response.iter_lines():
                if line:
                    yield json.loads(line)
    except requests.exceptions.ConnectionError:
        yield {"type": "error", "detail": OFFLINE}
    except requests.exceptions.RequestException:
        yield {"type": "error", "detail": TIMED_OUT}


@st.cache_data(ttl=30, show_spinner=False)
def service_status():
    try:
        return get("/health").json(), get("/model-info").json()
    except requests.exceptions.RequestException:
        return None, None


@st.cache_data(show_spinner=False)
def fetch_file(url):
    response = get(url)
    return response.content if response.ok else None

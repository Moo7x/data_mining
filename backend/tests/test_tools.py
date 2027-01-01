"""The agent's tools, driven directly with a stand-in database and prediction service."""

from datetime import date, timedelta

import pytest

from app.agent import tools as tools_module
from app.agent.tools import RequestContext, build_tools


class FakeDatabase:
    def __init__(self):
        self.cases = {}

    def save_case(self, case, owner=None):
        case_id = f"C-{len(self.cases) + 1:08d}"
        self.cases[case_id] = {"case_id": case_id, "created_at": date.today(), **case}
        return case_id

    def update_case(self, case_id, fields):
        self.cases[case_id].update(fields)

    def get_case(self, case_id):
        return self.cases.get(case_id)


class FakeResponse:
    status_code = 200

    def __init__(self, payload):
        self.payload = payload

    def raise_for_status(self):
        pass

    def json(self):
        return {"fail_probability": 0.31, "risk_band": "medium", "average_fail_rate": 0.28,
                "problem_areas": [{"area": "lamps", "label": "Lamps", "probability": 0.12, "typical": 0.11, "manual_section": "4"}],
                "factors": [], "used_previous_test": "previous_test" in self.payload, "notes": []}


@pytest.fixture
def kit(monkeypatch):
    sent = []

    def post(url, json, timeout):
        sent.append(json)
        return FakeResponse(json)

    monkeypatch.setattr(tools_module.requests, "post", post)
    ctx, database = RequestContext(), FakeDatabase()
    by_name = {tool.name: tool for tool in build_tools(ctx, rag=None, database=database, predict_url="http://test/predict")}
    return ctx, database, by_name, sent


CAR = {"make": "Vauxhall", "model": "Corsa", "fuel": "Petrol", "first_use_date": "2012-05-01", "mileage": 110000}


def test_failed_areas_alone_still_send_the_previous_test(kit):
    ctx, _, tools, sent = kit
    tools["predict_mot_risk"].invoke(**CAR, previous_failed_areas=["suspension", "lamps"])
    assert sent[0]["previous_test"]["result"] == "fail"
    assert sent[0]["previous_test"]["failed_areas"] == ["suspension", "lamps"]
    assert ctx.prediction["used_previous_test"] is True


def test_advisories_without_a_result_are_sent_back_as_a_question(kit):
    ctx, _, tools, sent = kit
    reply = tools["predict_mot_risk"].invoke(**CAR, previous_advisory_areas=["tyres"])
    assert reply.startswith("MISSING DETAIL") and not sent and ctx.prediction is None


def test_saving_twice_in_one_request_keeps_one_case(kit):
    ctx, database, tools, _ = kit
    tools["predict_mot_risk"].invoke(**CAR)
    tools["save_case"].invoke(checks=["Check the lamps"])
    tools["save_case"].invoke(checks=["Check the lamps", "Check the tyres"])
    assert len(database.cases) == 1
    assert len(database.cases[ctx.case_id]["checklist"]) == 2
    assert [action["type"] for action in ctx.actions] == ["case_saved"]


def test_actions_need_a_saved_case_and_say_what_to_do(kit):
    _, _, tools, _ = kit
    assert "call save_case first" in tools["create_checklist_pdf"].invoke()
    assert "call predict_mot_risk first" in tools["save_case"].invoke(checks=["x"])


def test_a_reminder_in_the_past_is_refused(kit):
    ctx, _, tools, _ = kit
    tools["predict_mot_risk"].invoke(**CAR)
    tools["save_case"].invoke(checks=["Check the lamps"])
    reply = tools["create_mot_reminder"].invoke(test_date="2020-01-10")
    assert reply.startswith("INVALID INPUT") and len(ctx.actions) == 1
    future = (date.today() + timedelta(days=40)).isoformat()
    assert "Calendar reminder created" in tools["create_mot_reminder"].invoke(test_date=future)


def test_each_tool_call_is_recorded_with_its_arguments(kit):
    ctx, _, tools, _ = kit
    tools["predict_mot_risk"].invoke(**CAR)
    assert ctx.tool_calls[0]["tool"] == "predict_mot_risk"
    assert ctx.tool_calls[0]["arguments"]["vehicle"]["make"] == "Vauxhall"

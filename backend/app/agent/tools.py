"""The agent's tools.

Tools are created per request and share one RequestContext. Whatever a tool
learns (the prediction, the passages it retrieved, the files it created) is
kept there, so the API response and the guardrail checks read facts from the
tools themselves and not from the model's wording.
"""

import json
import re
import time
from datetime import date
from dataclasses import dataclass, field
from typing import Annotated, Callable, Literal, Optional

import requests
from haystack.tools import tool
from pydantic import ValidationError

from ..actions.documents import build_checklist_pdf, build_reminder_ics
from ..model.features import AREAS, percent
from ..schemas import PredictRequest

AREA_CHAPTERS = {"lamps": ["4"], "suspension": ["5"], "tyres": ["5"], "brakes": ["1"], "visibility": ["3"],
                 "body": ["6", "A"], "emissions": ["8"], "steering": ["2"]}
PASSAGE_CHARS = 2500      # longer than the longest chunk, so no passage reaches the model cut short


@dataclass
class RequestContext:
    prediction: Optional[dict] = None
    vehicle: Optional[dict] = None
    sources: dict = field(default_factory=dict)      # "S1" -> source record
    actions: list = field(default_factory=list)
    case_id: Optional[str] = None
    tool_calls: list = field(default_factory=list)
    on_step: Optional[Callable] = None               # called with {"tool", "label"} when a tool starts
    owner: Optional[str] = None                      # the browser the request came from, if it named itself
    started: float = field(default_factory=time.time)

    def step(self, tool_name, label, **arguments):
        """Record that a tool started (kept in the log as the trajectory) and tell the caller, if it listens."""
        self.tool_calls.append({"tool": tool_name, "label": label, "at_seconds": round(time.time() - self.started, 2),
                                **({"arguments": arguments} if arguments else {})})
        if self.on_step:
            self.on_step({"tool": tool_name, "label": label})

    def register(self, document):
        chunk_id = document.meta["chunk_id"]
        for source_id, source in self.sources.items():
            if source["chunk_id"] == chunk_id:
                return source_id
        source_id = f"S{len(self.sources) + 1}"
        meta = document.meta
        self.sources[source_id] = {
            "id": source_id,
            "chunk_id": chunk_id,
            "title": meta["page_title"] if meta["source_type"] == "manual" else meta["source"],
            "section": meta["section"],
            "url": meta["url"],
            "text": document.content[:PASSAGE_CHARS],     # what the agent was shown; used to verify its answer
        }
        return source_id


def _validation_message(error):
    problems = "; ".join(f"{'.'.join(str(p) for p in e['loc'])}: {e['msg']}" for e in error.errors())
    return f"INVALID INPUT. Ask the user to correct it. Problems: {problems}"


def create_pdf_for_case(ctx, database):
    """Check that the saved case renders as a PDF, then record the action and its download address."""
    build_checklist_pdf(database.get_case(ctx.case_id))
    url = f"/cases/{ctx.case_id}/checklist.pdf"
    database.update_case(ctx.case_id, {"report": url})
    ctx.actions.append({"type": "checklist_pdf", "case_id": ctx.case_id, "url": url})


def build_tools(ctx, rag, database, predict_url):
    @tool
    def predict_mot_risk(
        make: Annotated[str, "Manufacturer, e.g. Ford"],
        model: Annotated[str, "Model name, e.g. Fiesta"],
        fuel: Annotated[Literal["Petrol", "Diesel", "Hybrid", "Electric", "Other"], "Fuel type"],
        first_use_date: Annotated[str, "Date of first registration as YYYY-MM-DD. If only the year is known use 1 July of that year"],
        mileage: Annotated[int, "Current odometer reading in miles"],
        engine_cc: Annotated[Optional[int], "Engine size in cc if the user gave it"] = None,
        postcode_area: Annotated[Optional[str], "First one or two letters of the test centre's postcode, e.g. M or SW"] = None,
        test_date: Annotated[Optional[str], "Planned MOT date as YYYY-MM-DD if the user gave one"] = None,
        previous_result: Annotated[Optional[Literal["pass", "fail"]], "Result of the first attempt at the last MOT, if the user "
                         "mentioned it. fail also when the car failed first and passed after a repair or a retest"] = None,
        previous_advisories: Annotated[Optional[int], "Number of advisory notes at the last MOT, if the user gave a count"] = None,
        previous_advisory_areas: Annotated[Optional[list[str]], "Areas with advisory notes at the last MOT, one entry per note. "
                                 "Allowed: lamps, suspension, tyres, brakes, visibility, body, emissions, steering"] = None,
        previous_failed_areas: Annotated[Optional[list[str]], "Areas that failed at the last MOT. Same allowed values"] = None,
        previous_mileage: Annotated[Optional[int], "Odometer reading at the last MOT"] = None,
        previous_test_date: Annotated[Optional[str], "Date of the last MOT as YYYY-MM-DD"] = None,
    ) -> str:
        """Estimate the chance that a car fails its next MOT and rank the areas most likely to cause the failure.
        Needs make, model, fuel, first registration date and mileage. Do not call it with guessed values."""
        ctx.step("predict_mot_risk", f"Estimating the risk for the {make} {model}".strip())
        body = {"vehicle": {"make": make, "model": model, "fuel": fuel, "first_use_date": first_use_date,
                            "mileage": mileage, "engine_cc": engine_cc, "postcode_area": postcode_area, "test_date": test_date}}
        # what the user said about the last MOT is never dropped: failed areas mean it failed, and
        # advisory notes without a stated result are sent back as a question for the user
        if not previous_result and previous_failed_areas:
            previous_result = "fail"
        if not previous_result and (previous_advisory_areas or previous_advisories or previous_mileage or previous_test_date):
            return ("MISSING DETAIL. The user mentioned the last MOT but not its result. Ask whether the car passed "
                    "or failed that test, then call this tool again.")
        if previous_result:
            body["previous_test"] = {"result": previous_result.lower(), "test_date": previous_test_date,
                                     "mileage": previous_mileage, "advisories": previous_advisories,
                                     "advisory_areas": previous_advisory_areas or [],
                                     "failed_areas": previous_failed_areas or []}
        try:
            validated = PredictRequest(**body)
        except ValidationError as error:
            return _validation_message(error)

        payload = json.loads(validated.model_dump_json(exclude_none=True))
        ctx.tool_calls[-1]["arguments"] = payload
        response = requests.post(predict_url, json=payload, timeout=30)
        if response.status_code == 422:
            return f"INVALID INPUT. Ask the user to correct it. Details: {response.text[:300]}"
        response.raise_for_status()

        ctx.prediction = response.json()
        ctx.vehicle = payload["vehicle"]
        ctx.vehicle["previous_test"] = payload.get("previous_test")
        top = ctx.prediction["problem_areas"][:4]
        return json.dumps({
            "fail_probability": f"{percent(ctx.prediction['fail_probability'])}%",
            "risk_band": ctx.prediction["risk_band"],
            "average_for_all_cars": f"{percent(ctx.prediction['average_fail_rate'])}%",
            "most_likely_problem_areas": [{"area": a["area"], "label": a["label"], "probability": f"{percent(a['probability'])}%",
                                           "typical_for_all_cars": f"{percent(a['typical'])}%"} for a in top],
            "main_factors": [f"{f['description']} ({f['effect']} the risk)" for f in ctx.prediction["factors"]],
            "used_previous_test": ctx.prediction["used_previous_test"],
            "notes_to_pass_on_to_the_user": ctx.prediction.get("notes", []),
        })

    @tool
    def search_mot_manual(
        query: Annotated[str, "What to look up, in plain words, e.g. 'tyre tread depth and damage'"],
        area: Annotated[Optional[str], "Limit the search to one problem area: lamps, suspension, tyres, brakes, "
                                       "visibility, body, emissions or steering. Leave empty for general MOT questions"] = None,
    ) -> str:
        """Search the official MOT inspection manual and the GOV.UK MOT guidance. Returns passages with ids such as S1.
        Cite these ids in the answer."""
        if area and area not in AREA_CHAPTERS:
            return f"Unknown area '{area}'. Allowed: {', '.join(AREA_CHAPTERS)}."
        ctx.step("search_mot_manual", f"Searching the inspection manual: {AREAS[area]['label'].lower() if area else query[:60]}",
                 query=query, area=area)
        if area:
            documents = rag.retrieve(query, top_k=3, chapters=AREA_CHAPTERS[area])
            documents += rag.retrieve(query, top_k=1, source_type="publication")
        else:
            documents = rag.retrieve(query, top_k=8)
        if not documents:
            return "No relevant passage found in the knowledge base."

        blocks = []
        for document in documents:
            source_id = ctx.register(document)
            blocks.append(f"[{source_id}] {document.content[:PASSAGE_CHARS]}")
        return "\n\n".join(blocks)

    @tool
    def save_case(
        checks: Annotated[list[str], "The checklist, one item per entry, each starting with the id of the passage it is "
                                     "based on, e.g. 'S2: Check every tyre has at least 1.6 mm of tread'"],
    ) -> str:
        """Save the advice for this car as a case record. Requires a prediction made in this conversation turn."""
        if not ctx.prediction:
            return "Cannot save: call predict_mot_risk first."
        ctx.step("save_case", "Saving the case")
        items = []
        for entry in checks[:15]:
            match = re.match(r"\s*\[?(S\d+)\]?\s*[:\-]\s*(.+)", entry, flags=re.DOTALL)
            source_id, text = (match.group(1), match.group(2)) if match else (None, entry)
            if source_id not in ctx.sources:
                source_id = None
            items.append({"text": text.strip()[:400], "source": source_id})
        cited = {item["source"] for item in items if item["source"]}
        case = {
            "vehicle": ctx.vehicle,
            "prediction": ctx.prediction,
            "checklist": items,
            "sources": [{k: v for k, v in source.items() if k not in ("chunk_id", "text")}
                        for source_id, source in ctx.sources.items() if source_id in cited],
        }
        if ctx.case_id:
            # a second call in the same request replaces the checklist; it does not create a second case
            database.update_case(ctx.case_id, case)
            return f"Case {ctx.case_id} updated with {len(items)} checklist items."
        ctx.case_id = database.save_case(case, owner=ctx.owner)
        ctx.actions.append({"type": "case_saved", "case_id": ctx.case_id, "items": len(items)})
        return f"Saved as case {ctx.case_id} with {len(items)} checklist items."

    @tool
    def create_checklist_pdf() -> str:
        """Create a PDF of the checklist from the saved case. Use it whenever the user wants a checklist, something
        printable or downloadable, a report or a PDF. Call save_case first."""
        if not ctx.case_id:
            return "Cannot create the PDF: call save_case first."
        ctx.step("create_checklist_pdf", "Creating the checklist PDF")
        create_pdf_for_case(ctx, database)
        return f"PDF checklist created for case {ctx.case_id}."

    @tool
    def create_mot_reminder(
        test_date: Annotated[str, "Date of the MOT test as YYYY-MM-DD"],
        days_before: Annotated[int, "How many days before the test to be reminded"] = 7,
    ) -> str:
        """Create a calendar reminder (.ics file) ahead of the MOT date. Call save_case first."""
        if not ctx.case_id:
            return "Cannot create the reminder: call save_case first."
        ctx.step("create_mot_reminder", "Creating the calendar reminder")
        days_before = max(1, min(days_before, 60))
        try:
            name = f"{ctx.vehicle['make']} {ctx.vehicle['model']}".title()
            _, remind_on = build_reminder_ics(ctx.case_id, test_date, name, days_before)
        except ValueError:
            return "INVALID INPUT: test_date must be a real date in the form YYYY-MM-DD."
        if remind_on < date.today():
            return ("INVALID INPUT: that reminder would fall in the past. Ask the user for the date of the "
                    "coming MOT, or use fewer days before it.")
        url = f"/cases/{ctx.case_id}/reminder.ics"
        database.update_case(ctx.case_id, {"reminder": {"url": url, "remind_on": remind_on.isoformat(), "test_date": test_date,
                                                        "days_before": days_before, "vehicle_name": name}})
        ctx.actions.append({"type": "calendar_reminder", "case_id": ctx.case_id, "url": url, "remind_on": remind_on.isoformat()})
        return f"Calendar reminder created for {remind_on:%d %B %Y}."

    return [predict_mot_risk, search_mot_manual, save_case, create_checklist_pdf, create_mot_reminder]


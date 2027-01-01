import json
import logging
import os
import queue
import threading
from contextlib import asynccontextmanager
from datetime import datetime, timezone

from typing import Optional

from fastapi import Depends, FastAPI, Header, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response, StreamingResponse

from .actions.documents import build_checklist_pdf, build_reminder_ics
from .agent.agent import AdvisorAgent
from .agent.guardrails import screen_input
from .config import settings
from .db.mongo import Database
from .limits import rate_limit, within_budget
from .model.predictor import Predictor
from .rag.pipeline import RagPipeline
from .schemas import AgentRequest, AgentResponse, Answer, PredictRequest, PredictResponse, Question

logger = logging.getLogger("mot_advisor")
UNAVAILABLE = "The language model is not available at the moment. Please try again later."
LIMITS = {429: {"description": "Too many requests from this client in the last minute"},
          503: {"description": "The language model is unavailable, or the daily token budget is used up"}}
logging.getLogger("haystack").setLevel(logging.ERROR)


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.predictor = Predictor(settings.artifacts_dir)
    app.state.database = Database()
    if app.state.database.ping():
        app.state.database.ensure_indexes()
    app.state.rag = RagPipeline()
    predict_url = os.getenv("PREDICT_URL", "http://127.0.0.1:8000/predict")
    app.state.agent = AdvisorAgent(app.state.rag, app.state.database, predict_url)
    yield


app = FastAPI(
    title="MOT Advisor API",
    description="Risk prediction, question answering and an agent for car owners preparing for the MOT test.",
    version="1.0.0",
    lifespan=lifespan,
)


# The page runs in the browser and is served from another origin, so that origin is allowed explicitly.
app.add_middleware(CORSMiddleware, allow_origins=list(settings.frontend_origins), allow_methods=["GET", "POST", "DELETE"],
                   allow_headers=["Content-Type", "X-Client-Id"], expose_headers=["Content-Disposition", "Retry-After"])


def client_id(x_client_id: Optional[str] = Header(default=None, pattern=r"^[A-Za-z0-9_-]{8,64}$")):
    """A random id the page keeps in the browser. Saved cases are listed for, and can be deleted by,
    the browser that created them. It identifies a browser, not a person, and is not a login."""
    return x_client_id


def _log(action, *args, **kwargs):
    """Database logging must never break a response."""
    try:
        action(*args, **kwargs)
    except Exception as error:
        logger.warning("could not write to the database: %s", type(error).__name__)


@app.get("/health", tags=["service"])
def health(request: Request):
    """Whether the model is loaded, how many passages are indexed and whether the database answers."""
    state = request.app.state
    return {
        "status": "ok",
        "model_version": state.predictor.info["version"],
        "knowledge_base_chunks": state.rag.store.count_documents(),
        "database": "up" if state.database.ping() else "down",
        "retention_days": settings.retention_days,
    }


@app.get("/model-info", tags=["prediction"])
def model_info(request: Request):
    """Training data, features and test results of the model being served."""
    return request.app.state.predictor.info


@app.get("/vehicle-names", tags=["prediction"])
def vehicle_names(request: Request):
    """Makes and models the model knows, in the spelling of the DVSA data. The page offers them as suggestions."""
    return request.app.state.predictor.vehicle_names


@app.post("/predict", response_model=PredictResponse, tags=["prediction"])
def predict(body: PredictRequest, request: Request):
    """Probability of failing the next MOT, the likely problem areas and the main factors."""
    state = request.app.state
    previous = body.previous_test.model_dump() if body.previous_test else None
    result = state.predictor.predict(body.vehicle.model_dump(), previous)
    _log(state.database.log_prediction, body.model_dump(mode="json"), result, source="api")
    return result


@app.post("/ask", response_model=Answer, tags=["question answering"],
          dependencies=[Depends(rate_limit), Depends(within_budget)], responses=LIMITS)
def ask(body: Question, request: Request):
    """Answer a question about the MOT from the inspection manual and GOV.UK guidance, with sources."""
    state = request.app.state
    allowed, cleaned, flags, refusal = screen_input(body.question)
    if not allowed:
        _log(state.database.log_interaction, {"kind": "ask", "message": cleaned, "input_flags": flags, "blocked": True, "answer": refusal})
        return {"answer": refusal, "answered": False, "sources": []}
    try:
        result = state.rag.answer(cleaned)
    except Exception as error:
        logger.error("question answering failed: %s", type(error).__name__)
        _log(state.database.log_interaction, {"kind": "ask", "message": cleaned, "input_flags": flags, "blocked": False,
                                              "error": type(error).__name__})
        raise HTTPException(status_code=503, detail=UNAVAILABLE)
    _log(state.database.log_interaction, {"kind": "ask", "message": cleaned, "input_flags": flags, "blocked": False,
                                          "answer": result["answer"], "answered": result["answered"],
                                          "sources": result["sources"], "retrieved": result["retrieved"],
                                          "usage": result["usage"], "seconds": result.get("seconds")})
    return result


@app.post("/agent", response_model=AgentResponse, tags=["agent"],
          dependencies=[Depends(rate_limit), Depends(within_budget)], responses=LIMITS)
def agent(body: AgentRequest, request: Request, owner: Optional[str] = Depends(client_id)):
    """Send a request to the agent. It decides which tools to call and returns the answer with its evidence."""
    return request.app.state.agent.run(body.message, body.session_id, owner=owner)


@app.post("/agent/stream", tags=["agent"], dependencies=[Depends(rate_limit), Depends(within_budget)], responses=LIMITS)
def agent_stream(body: AgentRequest, request: Request, owner: Optional[str] = Depends(client_id)):
    """The same request as /agent, answered as a stream of JSON lines: one `step` line each time
    the agent starts a tool, then one `result` line holding the /agent response."""
    advisor, events = request.app.state.agent, queue.Queue()

    def work():
        try:
            result = advisor.run(body.message, body.session_id, on_step=lambda step: events.put({"type": "step", **step}),
                                 owner=owner)
            events.put({"type": "result", "data": AgentResponse(**result).model_dump(mode="json")})
        except Exception as error:
            logger.error("agent stream failed: %s", type(error).__name__)
            events.put({"type": "error", "detail": UNAVAILABLE})
        finally:
            events.put(None)

    threading.Thread(target=work, daemon=True).start()

    def lines():
        while (event := events.get()) is not None:
            yield json.dumps(event) + "\n"

    return StreamingResponse(lines(), media_type="application/x-ndjson")


@app.get("/stats", tags=["service"])
def stats(request: Request):
    """Summary of what has been logged: requests, blocked inputs, tool use, response times and token use."""
    database = request.app.state.database
    midnight = datetime.now(timezone.utc).replace(hour=0, minute=0, second=0, microsecond=0)

    def with_cost(usage):
        cost = (usage["prompt_tokens"] * settings.price_input + usage["completion_tokens"] * settings.price_output) / 1e6
        return {**usage, "estimated_cost_usd": round(cost, 4)}

    return {**database.stats(),
            "language_model": {"model": settings.chat_model, "all_time": with_cost(database.token_usage()),
                               "today": with_cost(database.token_usage(since=midnight)),
                               "daily_token_budget": settings.daily_token_budget}}


@app.get("/cases", tags=["cases"])
def list_cases(request: Request, limit: int = Query(default=20, ge=1, le=100), owner: Optional[str] = Depends(client_id)):
    """Cases saved by the agent, most recent first: those of the calling browser when it sends its
    X-Client-Id header, otherwise those created without one."""
    return request.app.state.database.recent_cases(limit, owner=owner)


@app.get("/cases/{case_id}", tags=["cases"])
def get_case(case_id: str, request: Request):
    """One saved case: the car, the prediction, the checklist and its sources."""
    case = request.app.state.database.get_case(case_id)
    if not case:
        raise HTTPException(status_code=404, detail="case not found")
    return case


@app.delete("/cases/{case_id}", status_code=204, tags=["cases"])
def delete_case(case_id: str, request: Request, owner: Optional[str] = Depends(client_id)):
    """Delete a saved case with its checklist, file links and reminder. Only the browser that created it can."""
    if not request.app.state.database.delete_case(case_id, owner=owner):
        raise HTTPException(status_code=404, detail="case not found")
    return Response(status_code=204)


def _download(content, media_type, filename):
    return Response(content, media_type=media_type, headers={"Content-Disposition": f'attachment; filename="{filename}"'})


@app.get("/cases/{case_id}/checklist.pdf", tags=["cases"])
def checklist_pdf(case_id: str, request: Request):
    """The checklist of a saved case, built from the stored case when it is requested."""
    case = request.app.state.database.get_case(case_id)
    if not case or not case.get("report"):
        raise HTTPException(status_code=404, detail="file not found")
    return _download(build_checklist_pdf(case), "application/pdf", f"{case_id}.pdf")


@app.get("/cases/{case_id}/reminder.ics", tags=["cases"])
def reminder_ics(case_id: str, request: Request):
    """The calendar reminder of a saved case as an .ics file."""
    case = request.app.state.database.get_case(case_id)
    reminder = (case or {}).get("reminder")
    if not reminder:
        raise HTTPException(status_code=404, detail="file not found")
    name = reminder.get("vehicle_name") or f"{case['vehicle']['make']} {case['vehicle']['model']}".title()
    text, _ = build_reminder_ics(case_id, reminder["test_date"], name, reminder.get("days_before", 7))
    return _download(text, "text/calendar", f"{case_id}.ics")

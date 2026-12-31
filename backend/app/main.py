import logging
import os
from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.responses import Response

from .actions.documents import build_checklist_pdf, build_reminder_ics
from .agent.agent import AdvisorAgent
from .agent.guardrails import screen_input
from .config import settings
from .db.mongo import Database
from .limits import rate_limit
from .model.predictor import Predictor
from .rag.pipeline import RagPipeline
from .schemas import AgentRequest, AgentResponse, Answer, PredictRequest, PredictResponse, Question

logger = logging.getLogger("mot_advisor")
UNAVAILABLE = "The language model is not available at the moment. Please try again later."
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


def _log(action, *args, **kwargs):
    """Database logging must never break a response."""
    try:
        action(*args, **kwargs)
    except Exception as error:
        logger.warning("could not write to the database: %s", type(error).__name__)


@app.get("/health", tags=["service"])
def health(request: Request):
    state = request.app.state
    return {
        "status": "ok",
        "model_version": state.predictor.info["version"],
        "knowledge_base_chunks": state.rag.store.count_documents(),
        "database": "up" if state.database.ping() else "down",
    }


@app.get("/model-info", tags=["prediction"])
def model_info(request: Request):
    """Training data, features and test results of the model being served."""
    return request.app.state.predictor.info


@app.post("/predict", response_model=PredictResponse, tags=["prediction"])
def predict(body: PredictRequest, request: Request):
    """Probability of failing the next MOT, the likely problem areas and the main factors."""
    state = request.app.state
    previous = body.previous_test.model_dump() if body.previous_test else None
    result = state.predictor.predict(body.vehicle.model_dump(), previous)
    _log(state.database.log_prediction, body.model_dump(mode="json"), result, source="api")
    return result


@app.post("/ask", response_model=Answer, tags=["question answering"], dependencies=[Depends(rate_limit)])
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


@app.post("/agent", response_model=AgentResponse, tags=["agent"], dependencies=[Depends(rate_limit)])
def agent(body: AgentRequest, request: Request):
    """Send a request to the agent. It decides which tools to call and returns the answer with its evidence."""
    return request.app.state.agent.run(body.message, body.session_id)


@app.get("/stats", tags=["service"])
def stats(request: Request):
    """Summary of what has been logged: requests, blocked inputs, tool use and response times."""
    return request.app.state.database.stats()


@app.get("/cases", tags=["cases"])
def list_cases(request: Request, limit: int = 20):
    """Cases saved by the agent, most recent first."""
    return request.app.state.database.recent_cases(min(limit, 100))


@app.get("/cases/{case_id}", tags=["cases"])
def get_case(case_id: str, request: Request):
    case = request.app.state.database.get_case(case_id)
    if not case:
        raise HTTPException(status_code=404, detail="case not found")
    return case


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
    case = request.app.state.database.get_case(case_id)
    reminder = (case or {}).get("reminder")
    if not reminder:
        raise HTTPException(status_code=404, detail="file not found")
    name = reminder.get("vehicle_name") or f"{case['vehicle']['make']} {case['vehicle']['model']}".title()
    text, _ = build_reminder_ics(case_id, reminder["test_date"], name, reminder.get("days_before", 7))
    return _download(text, "text/calendar", f"{case_id}.ics")

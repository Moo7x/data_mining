"""MongoDB access. One collection per kind of record:

    predictions   every call to the model, with its input and output
    interactions  every agent or question request: text, tools called, checks, timing
    cases         records the agent saved for a car (prediction plus checklist)
    sessions      conversation history per browser session

Predictions, interactions and sessions expire after RETENTION_DAYS. A case stays until its owner deletes it.
"""

import uuid
from datetime import datetime, timezone

from pymongo import DESCENDING, MongoClient
from pymongo.errors import OperationFailure

from ..config import settings


def _now():
    return datetime.now(timezone.utc)


class Database:
    def __init__(self, url=None, name=None):
        self.client = MongoClient(url or settings.mongo_url, serverSelectionTimeoutMS=3000)
        self.db = self.client[name or settings.mongo_db]

    def ping(self):
        try:
            self.client.admin.command("ping")
            return True
        except Exception:
            return False

    def ensure_indexes(self):
        self.db.cases.create_index("case_id", unique=True)
        self.db.sessions.create_index("session_id", unique=True)
        self.db.cases.create_index([("owner", DESCENDING), ("created_at", DESCENDING)])
        self._expiring_index("interactions", "created_at")
        self._expiring_index("predictions", "created_at")
        self._expiring_index("sessions", "updated_at")

    def _expiring_index(self, collection, field):
        """Index a date field and let MongoDB delete documents older than the retention period."""
        keys = [(field, DESCENDING)]
        if settings.retention_days <= 0:
            self.db[collection].create_index(keys)
            return
        seconds = settings.retention_days * 86400
        try:
            self.db[collection].create_index(keys, expireAfterSeconds=seconds)
        except OperationFailure:
            # the index exists with another setting (an older database): change it in place
            self.db.command("collMod", collection, index={"keyPattern": {field: DESCENDING}, "expireAfterSeconds": seconds})

    def log_prediction(self, request, response, source):
        self.db.predictions.insert_one({"created_at": _now(), "source": source, "request": request, "response": response})

    def log_interaction(self, record):
        self.db.interactions.insert_one({"created_at": _now(), **record})

    def save_case(self, case, owner=None):
        case_id = "C-" + uuid.uuid4().hex[:8].upper()
        self.db.cases.insert_one({"case_id": case_id, "created_at": _now(), "owner": owner, **case})
        return case_id

    def update_case(self, case_id, fields):
        self.db.cases.update_one({"case_id": case_id}, {"$set": fields})

    def get_case(self, case_id):
        return self.db.cases.find_one({"case_id": case_id}, {"_id": 0, "owner": 0})

    def delete_case(self, case_id, owner=None):
        """Delete a case. A case created from a browser can only be deleted from that browser."""
        if not owner:
            return False        # a case without an owner belongs to no browser and is not deleted through the API
        return self.db.cases.delete_one({"case_id": case_id, "owner": owner}).deleted_count == 1

    def recent_cases(self, limit=20, owner=None):
        """The cases of one browser, or the cases created without a client id when none is given."""
        fields = {"_id": 0, "case_id": 1, "created_at": 1, "vehicle": 1, "prediction.fail_probability": 1,
                  "prediction.risk_band": 1, "report": 1, "reminder": 1}
        return list(self.db.cases.find({"owner": owner}, fields).sort("created_at", DESCENDING).limit(limit))

    def history(self, session_id, limit=6):
        session = self.db.sessions.find_one({"session_id": session_id}, {"messages": {"$slice": -limit}})
        return session["messages"] if session else []

    def append_messages(self, session_id, messages):
        stamped = [{**m, "at": _now()} for m in messages]
        self.db.sessions.update_one({"session_id": session_id}, {"$push": {"messages": {"$each": stamped}},
                                                                 "$set": {"updated_at": _now()},
                                                                 "$setOnInsert": {"created_at": _now()}}, upsert=True)

    def token_usage(self, since=None):
        """Tokens used by the language model, as logged with each request."""
        match = {"usage.prompt_tokens": {"$exists": True}}
        if since:
            match["created_at"] = {"$gte": since}
        rows = list(self.db.interactions.aggregate([{"$match": match}, {"$group": {
            "_id": None, "prompt": {"$sum": "$usage.prompt_tokens"}, "completion": {"$sum": "$usage.completion_tokens"}}}]))
        return {"prompt_tokens": rows[0]["prompt"], "completion_tokens": rows[0]["completion"]} if rows else \
               {"prompt_tokens": 0, "completion_tokens": 0}

    def stats(self):
        totals = {name: self.db[name].estimated_document_count() for name in ("predictions", "interactions", "cases", "sessions")}
        by_kind = {row["_id"]: row for row in self.db.interactions.aggregate([{"$group": {
            "_id": "$kind",
            "requests": {"$sum": 1},
            "blocked": {"$sum": {"$cond": [{"$eq": ["$blocked", True]}, 1, 0]}},
            "fallback_answers": {"$sum": {"$cond": [{"$eq": ["$checks.fallback_used", True]}, 1, 0]}},
            "mean_seconds": {"$avg": "$seconds"},
        }}])}
        for row in by_kind.values():
            row.pop("_id")
            row["mean_seconds"] = round(row["mean_seconds"], 2) if row["mean_seconds"] is not None else None
        tools = {row["_id"]: row["calls"] for row in self.db.interactions.aggregate([
            {"$unwind": "$tools_used"}, {"$group": {"_id": "$tools_used", "calls": {"$sum": 1}}}])}
        return {"documents": totals, "interactions": by_kind, "tool_calls": tools}

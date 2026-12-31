"""Two limits on the endpoints that call the language model, because each call costs money.

A client is limited to a fixed number of calls per minute, counted in memory.
One process is enough for this application; with several workers the counters
would have to live in the database instead. The service as a whole is limited
to a number of tokens per day, counted from the usage logged with each request.
"""

import threading
import time
from collections import defaultdict, deque
from datetime import datetime, timezone

from fastapi import HTTPException, Request

from .config import settings


class RateLimiter:
    def __init__(self, limit, window_seconds=60):
        self.limit = limit
        self.window = window_seconds
        self.calls = defaultdict(deque)
        self.lock = threading.Lock()

    def check(self, client):
        now = time.monotonic()
        with self.lock:
            recent = self.calls[client]
            while recent and now - recent[0] > self.window:
                recent.popleft()
            if len(recent) >= self.limit:
                retry_after = int(self.window - (now - recent[0])) + 1
                raise HTTPException(status_code=429, detail="Too many requests. Please wait a moment.",
                                    headers={"Retry-After": str(retry_after)})
            recent.append(now)


limiter = RateLimiter(settings.requests_per_minute)


def rate_limit(request: Request):
    limiter.check(request.client.host if request.client else "unknown")


BUDGET_REACHED = "The daily usage limit of this service has been reached. Please try again tomorrow."


def within_budget(request: Request):
    if not settings.daily_token_budget:
        return
    midnight = datetime.now(timezone.utc).replace(hour=0, minute=0, second=0, microsecond=0)
    try:
        used = request.app.state.database.token_usage(since=midnight)
    except Exception:
        return      # the limit must not take the service down when the database is unreachable
    if used["prompt_tokens"] + used["completion_tokens"] >= settings.daily_token_budget:
        raise HTTPException(status_code=503, detail=BUDGET_REACHED)

"""A small in-memory rate limit for the endpoints that call the language model.

Each request to /ask or /agent costs money, so a client is limited to a fixed
number of calls per minute. One process is enough for this application; with
several workers the counters would have to live in the database instead.
"""

import threading
import time
from collections import defaultdict, deque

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

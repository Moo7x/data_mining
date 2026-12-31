from types import SimpleNamespace

import pytest
from fastapi import HTTPException

from app import limits
from app.limits import RateLimiter


def test_calls_within_the_limit_pass_and_the_next_is_rejected():
    limiter = RateLimiter(limit=3, window_seconds=60)
    for _ in range(3):
        limiter.check("client-a")
    with pytest.raises(HTTPException) as error:
        limiter.check("client-a")
    assert error.value.status_code == 429
    assert int(error.value.headers["Retry-After"]) > 0


def test_clients_are_counted_separately():
    limiter = RateLimiter(limit=1, window_seconds=60)
    limiter.check("client-a")
    limiter.check("client-b")


class Usage:
    def __init__(self, tokens):
        self.tokens = tokens

    def token_usage(self, since=None):
        return {"prompt_tokens": self.tokens, "completion_tokens": 0}


def _request(tokens):
    return SimpleNamespace(app=SimpleNamespace(state=SimpleNamespace(database=Usage(tokens))))


def test_requests_are_refused_once_the_daily_token_budget_is_used(monkeypatch):
    monkeypatch.setattr(limits, "settings", SimpleNamespace(daily_token_budget=1000))
    limits.within_budget(_request(999))
    with pytest.raises(HTTPException) as error:
        limits.within_budget(_request(1000))
    assert error.value.status_code == 503


def test_a_budget_of_zero_switches_the_limit_off(monkeypatch):
    monkeypatch.setattr(limits, "settings", SimpleNamespace(daily_token_budget=0))
    limits.within_budget(_request(10**9))

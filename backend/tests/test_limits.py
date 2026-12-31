import pytest
from fastapi import HTTPException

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

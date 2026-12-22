from __future__ import annotations

import time
from collections import Counter

from fastapi import HTTPException, Request

from config.settings import settings

WINDOW_SECS = 60


class FixedWindowLimiter:
    # ponytail: counts live in this process, so N workers allow N times the limit.
    # Move the counter to Redis INCR if the API ever runs more than one worker.
    def __init__(self) -> None:
        self.counts: Counter[str] = Counter()
        self._window = -1

    def allow(self, client: str, limit: int, now: float) -> bool:
        window = int(now // WINDOW_SECS)
        if window != self._window:
            self._window = window
            self.counts.clear()
        self.counts[client] += 1
        return self.counts[client] <= limit


async def limit_predictions(request: Request) -> None:
    """Refuse a client over its per-minute budget. A limit of 0 turns this off.

    request.client is the socket peer. Behind the production proxy uvicorn rewrites it
    from the X-Forwarded-For that a trusted proxy sets, never from one the caller sent.
    """
    limit = settings.rate_limit_per_minute
    if not limit:
        return
    now = time.time()
    client = request.client.host if request.client else "unknown"
    if not request.app.state.limiter.allow(client, limit, now):
        retry = WINDOW_SECS - int(now % WINDOW_SECS)
        raise HTTPException(
            status_code=429,
            detail=f"Limit is {limit} predictions per minute. Try again in {retry} seconds.",
            headers={"Retry-After": str(retry)},
        )

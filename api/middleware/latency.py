from __future__ import annotations

import time
from collections import deque
from typing import Callable

from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request
from starlette.responses import Response

_latencies: deque[float] = deque(maxlen=1000)
_request_count: int = 0
_fraud_count: int = 0


def record_latency(latency_ms: float) -> None:
    _latencies.append(latency_ms)


def increment_request() -> None:
    global _request_count
    _request_count += 1


def increment_fraud() -> None:
    global _fraud_count
    _fraud_count += 1


def get_latency_percentiles() -> dict[str, float]:
    if not _latencies:
        return {"p50": 0.0, "p95": 0.0, "p99": 0.0}
    arr = sorted(_latencies)
    n = len(arr)

    def _pct(p: float) -> float:
        idx = max(0, int(p / 100.0 * n) - 1)
        return arr[min(idx, n - 1)]

    return {"p50": _pct(50), "p95": _pct(95), "p99": _pct(99)}


def get_request_count() -> int:
    return _request_count


def get_fraud_rate() -> float:
    if _request_count == 0:
        return 0.0
    return _fraud_count / _request_count


class LatencyMiddleware(BaseHTTPMiddleware):
    async def dispatch(self, request: Request, call_next: Callable) -> Response:
        start = time.perf_counter()
        response = await call_next(request)
        if request.url.path == "/predict":
            elapsed_ms = (time.perf_counter() - start) * 1000.0
            record_latency(elapsed_ms)
        return response

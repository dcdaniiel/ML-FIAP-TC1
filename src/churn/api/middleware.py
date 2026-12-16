"""Middleware de observabilidade: latência, X-Request-ID, métricas e log JSON por requisição."""

from __future__ import annotations

import logging
import time
import uuid

from fastapi import Request, Response

from churn.observability import (
    HTTP_REQUESTS_IN_PROGRESS,
    configure_logging,
    log_event,
    observe_http_request,
)

logger = configure_logging()


async def observability_middleware(request: Request, call_next) -> Response:
    """Mede latência, saturação, tamanho de payload, X-Request-ID e emite log JSON."""
    request_id = request.headers.get("X-Request-ID") or uuid.uuid4().hex[:12]
    request.state.request_id = request_id
    path = request.url.path
    method = request.method
    req_size = int(request.headers.get("content-length") or 0)
    start = time.perf_counter()

    if path != "/metrics":
        HTTP_REQUESTS_IN_PROGRESS.labels(method=method, path=path).inc()
    try:
        response = await call_next(request)
    finally:
        if path != "/metrics":
            HTTP_REQUESTS_IN_PROGRESS.labels(method=method, path=path).dec()

    duration_seconds = time.perf_counter() - start
    duration_ms = round(duration_seconds * 1000, 3)
    resp_size = int(response.headers.get("content-length") or 0)

    response.headers["X-Request-ID"] = request_id
    response.headers["X-Process-Time-Ms"] = f"{duration_ms:.3f}"

    if path != "/metrics":
        observe_http_request(
            method=method,
            path=path,
            status_code=response.status_code,
            duration_seconds=duration_seconds,
            request_size_bytes=req_size,
            response_size_bytes=resp_size,
        )
        log_event(
            logger,
            logging.INFO if response.status_code < 400 else logging.WARNING,
            "http_request",
            request_id=request_id,
            method=method,
            path=path,
            status_code=response.status_code,
            duration_ms=duration_ms,
            request_bytes=req_size,
            response_bytes=resp_size,
        )

    return response

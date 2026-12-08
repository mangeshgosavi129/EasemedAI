import json
import logging
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from time import perf_counter
from uuid import uuid4


logger = logging.getLogger("easemed.router")


@dataclass
class RequestTrace:
    request_id: str = field(default_factory=lambda: uuid4().hex)
    events: list[dict] = field(default_factory=list)
    routing_started: float | None = None
    retried: bool = False

    def record_fallback(self, primary: str, fallback: str, reason: str) -> None:
        self.retried = True
        log_event("fallback_selected", primary=primary, fallback=fallback, reason=reason)


_active_trace: ContextVar[RequestTrace | None] = ContextVar("easemed_trace", default=None)


@contextmanager
def capture_request():
    """Keep events isolated across simultaneous Streamlit sessions and reruns."""
    trace = RequestTrace()
    token = _active_trace.set(trace)
    try:
        yield trace
    finally:
        _active_trace.reset(token)


def log_event(event: str, *, level: int = logging.INFO, **metadata) -> None:
    """Callers supply operational metadata only. Never include request or response text."""
    record = {"event": event, **metadata}
    trace = _active_trace.get()
    if trace is not None:
        record["request_id"] = trace.request_id
        trace.events.append(record)
    logger.log(level, json.dumps(record))


def log_selection(primary: str, fallback: str, complexity: str) -> None:
    trace = _active_trace.get()
    timing = {}
    if trace is not None and trace.routing_started is not None:
        timing["latency_ms"] = round((perf_counter() - trace.routing_started) * 1000, 3)
    log_event("model_selected", primary=primary, fallback=fallback, complexity=complexity, **timing)


def log_attempt(
    model: str,
    *,
    latency_ms: float,
    input_tokens: int | None = None,
    output_tokens: int | None = None,
    error: Exception | None = None,
) -> None:
    """Record a completed attempt. Missing provider usage stays unknown."""
    log_event(
        "model_attempt",
        level=logging.ERROR if error is not None else logging.INFO,
        model=model,
        latency_ms=round(latency_ms, 3),
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        error_type=type(error).__name__ if error is not None else None,
        http_status=getattr(error, "status_code", None),
    )

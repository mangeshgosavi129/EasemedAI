from dataclasses import dataclass
from time import perf_counter

from . import config
from .input_guardrails import (
    GuardrailError, InputGuardrailError, History, ProcurementRequest, Quotation, QuotationFile, QuotationRequired,
    validate_attachment, validate_request,
)
from .prompts import EXTRACT_QUESTION
from .llm import VercelGatewayClient, fallback_reason, report_failure
from .request_logging import capture_request, log_event
from .router import ModelRouter, Route


@dataclass
class TurnResult:
    text: str
    ok: bool
    model: str | None
    events: list[dict]
    quotation: Quotation = ""
    question: str = ""


def _prepare_request(
    question: str, quotation: Quotation, attachment: tuple[str, bytes] | None, preview: bool, history: History,
) -> ProcurementRequest:
    if attachment is None:
        return validate_request(question, quotation, preview=preview, history=history)

    if not isinstance(attachment, tuple) or len(attachment) != 2 or not isinstance(question, str):
        raise InputGuardrailError("Provide a text question and one quotation file.")
    filename, contents = attachment
    quotation = validate_attachment(filename, contents)
    log_event("document_read", file_type=quotation.extension, file_bytes=len(contents))
    return validate_request(question if question.strip(" \r\n\t") else EXTRACT_QUESTION, quotation, preview=preview, inline_source=False)


def _generate(client, request: ProcurementRequest, route: Route, trace):
    try:
        return client.generate_request(model=route.primary, request=request)
    except Exception as error:
        reason = fallback_reason(error)
        if not reason or not route.fallback or route.fallback == route.primary:
            raise
        trace.record_fallback(route.primary, route.fallback, reason)

    return client.generate_request(model=route.fallback, request=request)


def run_turn(
    *,
    question: str,
    quotation: Quotation,
    mode: str,
    client=None,
    preview: bool = False,
    attachment: tuple[str, bytes] | None = None,
    history: History = (),
) -> TurnResult:
    """Validate, select, execute, and return the same per-turn trace used by server logs."""
    started = perf_counter()
    request = None
    with capture_request() as trace:
        def finish(text: str, status: str, model: str | None = None) -> TurnResult:
            elapsed_ms = (perf_counter() - started) * 1000
            log_event("request_finished", status=status, latency_ms=round(elapsed_ms, 3))
            return TurnResult(
                text, status in {"answered", "preview"}, model, trace.events,
                quotation=request.quotation if request else "",
                question=request.question if request else "",
            )

        valid_mode = mode in ("auto", "qwen", "claude")
        log_event("request_started", mode=mode if valid_mode else "unknown", preview=preview)
        if not valid_mode:
            log_event("input_rejected", error_type="InvalidRoutingMode")
            return finish("Select Auto, Qwen, or Claude.", "rejected")

        try:
            request = _prepare_request(question, quotation, attachment, preview, history)
        except QuotationRequired as exc:
            log_event("local_answer", reason="quotation_required")
            return finish(str(exc), "answered")
        except GuardrailError as exc:
            log_event("input_rejected", error_type=type(exc).__name__)
            return finish(str(exc), "rejected")

        if request.local_answer is not None:
            log_event("local_answer", reason=request.local_reason)
            return finish(request.local_answer, "answered")

        trace.routing_started = perf_counter()
        router = ModelRouter(config.OPEN_MODEL, config.CLAUDE_MODEL)
        pdf = isinstance(request.quotation, QuotationFile) and request.quotation.extension == "pdf"
        route = router.route_query(request.question, mode=mode, pdf=pdf)
        if preview:
            return finish(f"Selected {route.primary}. Fallback: {route.fallback}.", "preview", route.primary)

        try:
            if client is None:
                client = VercelGatewayClient()
            response = _generate(client, request, route, trace)
        except Exception as exc:
            message, status = report_failure(exc, retried=trace.retried)
            return finish(message, status)
        return finish(response.text, "answered", response.model)

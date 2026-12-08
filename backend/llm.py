import json
import logging
import os
from base64 import b64encode
from dataclasses import dataclass
from time import perf_counter

from openai import (
    APIConnectionError, APIError, APIResponseValidationError, APIStatusError, APITimeoutError, OpenAI,
)

from .input_guardrails import (
    GuardrailError, MIME_TYPES, ProcurementRequest, QuotationFile, validate_input, validate_request,
)
from .output_guardrails import OutputFormatError, OutputGuardrailError, validate_output
from .prompts import EXTRACT_QUESTION, SYSTEM_PROMPT
from .request_logging import log_attempt, log_event


@dataclass(frozen=True)
class ModelResponse:
    text: str
    model: str
    input_tokens: int | None = None
    output_tokens: int | None = None


class VercelGatewayClient:
    """Adapter for Vercel's OpenAI-compatible chat completions endpoint."""

    base_url = "https://ai-gateway.vercel.sh/v1"

    def __init__(self):
        key = os.getenv("AI_GATEWAY_API_KEY")
        self._client = OpenAI(
            api_key=key, base_url=self.base_url, timeout=30.0, max_retries=0
        )

    def generate(self, *, model: str, prompt: str) -> ModelResponse:
        """Original quote-only interface."""
        request = ProcurementRequest(EXTRACT_QUESTION, validate_input(prompt))
        return self.generate_request(model=model, request=request)

    def generate_request(self, *, model: str, request: ProcurementRequest) -> ModelResponse:
        # Public API callers may construct the dataclass directly.
        request = validate_request(
            request.question, request.quotation, inline_source=False, history=request.history,
        )
        if request.local_answer is not None:
            return ModelResponse(request.local_answer, "local", 0, 0)
        messages = [{"role": "system", "content": SYSTEM_PROMPT}]
        for question, answer in request.history:
            messages.append({"role": "user", "content": question})
            messages.append({"role": "assistant", "content": answer})

        options = {}
        if isinstance(request.quotation, QuotationFile):
            extension = request.quotation.extension
            if extension == "pdf" and model.startswith("google/gemini-"):
                options["response_format"] = {"type": "json_object"}
            encoded = b64encode(request.quotation.data).decode("ascii")
            content = [
                {"type": "text", "text": request.question},
                {"type": "file", "file": {
                    "filename": f"quotation.{extension}",
                    "file_data": f"data:{MIME_TYPES[extension]};base64,{encoded}",
                }},
            ]
        else:
            content = json.dumps(
                {"question": request.question, "quotation": request.quotation}, ensure_ascii=False,
            )
        messages.append({"role": "user", "content": content})
        started = perf_counter()
        usage = None
        try:
            completion = self._client.chat.completions.create(
                model=model,
                messages=messages,
                max_completion_tokens=4096,
                **options,
            )
            usage = completion.usage
            choice = completion.choices[0] if completion.choices else None
            finish = getattr(choice, "finish_reason", None)
            message = getattr(choice, "message", None)
            if finish == "content_filter" or getattr(message, "refusal", None):
                raise OutputGuardrailError("The provider withheld the answer for safety.")
            if finish in {"tool_calls", "function_call"} or any(
                getattr(message, field, None) for field in ("tool_calls", "function_call")
            ):
                raise OutputGuardrailError("Tool use is outside this procurement request.")
            if finish not in (None, "stop", "length"):
                raise OutputGuardrailError("The provider did not confirm a complete answer.")
            text = getattr(message, "content", None)
            if finish == "length" or not isinstance(text, str) or not text.strip():
                raise OutputFormatError("The gateway returned an incomplete response.")
            response = ModelResponse(
                text=text, model=completion.model or model,
                input_tokens=usage.prompt_tokens if usage else None,
                output_tokens=usage.completion_tokens if usage else None,
            )
            response = validate_output(response, quote=request.quotation)
        except Exception as exc:
            log_attempt(model, latency_ms=(perf_counter() - started) * 1000,
                        input_tokens=usage.prompt_tokens if usage else None,
                        output_tokens=usage.completion_tokens if usage else None, error=exc)
            raise
        log_attempt(response.model, latency_ms=(perf_counter() - started) * 1000,
                    input_tokens=response.input_tokens, output_tokens=response.output_tokens)
        return response


def fallback_reason(error: Exception) -> str | None:
    if isinstance(error, (OutputFormatError, APIResponseValidationError)):
        return "invalid_response_format"
    if isinstance(error, (APIConnectionError, ConnectionError, TimeoutError)):
        return "connection_failure"
    if not isinstance(error, APIError):
        return None
    body = error.body if isinstance(error.body, dict) else {}
    nested = body.get("error")
    details = nested if isinstance(nested, dict) else {}
    codes = {str(part.get(key, "")).casefold() for part in (body, details) for key in ("code", "type")}
    message = " ".join(str(value) for value in (
        error, body.get("message"), details.get("message"), nested if isinstance(nested, str) else "",
    )).casefold().replace("_", " ").replace("-", " ")
    # A policy refusal always wins over billing or availability signals.
    safety_codes = {"content_filter", "content_policy_violation", "safety_violation", "content_blocked"}
    if codes & safety_codes or any(word in message for word in (
        "content policy", "safety policy", "content filter", "safety violation",
        "blocked for safety", "safety refusal", "content moderation",
    )):
        return None
    if codes & {"insufficient_quota", "budget_exceeded", "insufficient_credits", "insufficient_balance"} or any(
        term in message for term in ("insufficient credit", "insufficient balance", "budget exceeded",
                                     "not enough credits", "out of credits", "insufficient funds")
    ):
        return "insufficient_credits"
    if not isinstance(error, APIStatusError):
        return "provider_error"
    status = error.status_code
    if status == 401 or "authentication_error" in codes:
        return "authentication_error"
    if status == 402:
        return "billing_error"
    if status in {403, 404} and (
        codes & {"model_not_found", "model_not_available", "model_access_denied"}
        or "free tier users do not have access to this model" in message
    ):
        return "model_unavailable"
    if status == 429:
        return "rate_limited"
    if status == 408 or status >= 500:
        return "provider_unavailable"
    return "provider_error"


def report_failure(error: Exception, *, retried: bool) -> tuple[str, str]:
    """Log safe metadata and return the user-facing message and turn status."""
    error_type = type(error).__name__
    reason = fallback_reason(error)
    http_status = getattr(error, "status_code", None)
    if isinstance(error, GuardrailError) and not (retried and reason):
        log_event("output_rejected", error_type=error_type)
        return str(error), "rejected"
    if isinstance(error, APIError) and reason is None:
        log_event("output_rejected", error_type=error_type, http_status=http_status)
        return "The provider withheld the answer for safety.", "rejected"

    log_event("request_failed", level=logging.ERROR, error_type=error_type, http_status=http_status, reason=reason)
    if retried and reason:
        if reason == "insufficient_credits":
            return "503 — Credits insufficient.", "failed"
        return "503 — Service temporarily unavailable.", "failed"
    if isinstance(error, APIStatusError):
        return f"Vercel AI Gateway returned HTTP {http_status}. Check the request log.", "failed"
    if isinstance(error, APITimeoutError):
        return "The model request timed out. Please try again.", "failed"
    if isinstance(error, APIConnectionError):
        return "Could not connect to Vercel AI Gateway. Please try again.", "failed"
    return "Could not complete the request. Check the request log.", "failed"

import json
import logging
from dataclasses import replace
from pathlib import Path

import streamlit as st

from backend.main import TurnResult, run_turn
from backend.input_guardrails import FILE_TYPES, MAX_HISTORY_TURNS, MAX_UPLOAD_MB


SAMPLE_QUOTE = "Paracetamol 500 mg, strip of 10 tablets, INR 12 per strip."

EVENT_NAMES = {
    "document_read": "Attachment read",
    "request_started": "Request started",
    "model_selected": "Routing decision",
    "model_attempt": "Model attempt",
    "fallback_selected": "Fallback selected",
    "input_rejected": "Input rejected",
    "output_rejected": "Output rejected",
    "local_answer": "Local answer",
    "request_failed": "Request failed",
    "request_finished": "Request finished",
}
LOG_FIELDS = {
    "file_type": "File type",
    "file_bytes": "File size (bytes)",
    "mode": "Mode",
    "preview": "Preview",
    "complexity": "Complexity",
    "primary": "Primary",
    "fallback": "Fallback",
    "model": "Model",
    "latency_ms": "Latency (ms)",
    "input_tokens": "Input tokens",
    "output_tokens": "Output tokens",
    "status": "Status",
    "error_type": "Error",
    "http_status": "HTTP status",
    "reason": "Reason",
}


def load_sample() -> None:
    st.session_state.question = SAMPLE_QUOTE


def new_chat() -> None:
    st.session_state.turns = []
    st.session_state.history = ()
    st.session_state.active_quotation = ""
    st.session_state.question = ""


def format_log_event(event: dict) -> str:
    kind = event["event"]
    parts = [EVENT_NAMES.get(kind, kind.replace("_", " ").capitalize())]
    for key, label in LOG_FIELDS.items():
        if key not in event:
            continue
        value = event[key]
        if value is None and key not in ("input_tokens", "output_tokens"):
            continue
        parts.append(f"{label}: {value if value is not None else 'unreported'}")
    return "  ·  ".join(parts)


def show_log(events: list[dict], *, expanded: bool) -> None:
    with st.expander("Request log", icon=":material/receipt_long:", expanded=expanded):
        if events and events[0].get("request_id"):
            st.text(f"Request ID: {events[0]['request_id']}")
        for event in events:
            st.text(format_log_event(event))


def show_answer(text: str) -> None:
    # Render validated extraction records as data, and other replies as plain text.
    try:
        data = json.loads(text)
    except ValueError:
        data = None
    items = data.get("items") if isinstance(data, dict) else None
    if isinstance(items, list) and items:
        st.dataframe(
            items,
            hide_index=True,
            column_config={
                "medicine_name": "Medicine",
                "strength": "Strength",
                "pack_size": "Pack size",
                "quoted_price": "Quoted price",
            },
            alt="Medicine details extracted from the vendor quotation.",
        )
    else:
        st.text(text)


def show_result(result: TurnResult, *, preview: bool, expanded: bool) -> None:
    with st.chat_message("assistant"):
        if result.ok:
            show_answer(result.text)
        else:
            st.error(result.text)
        if result.model:
            label = "Selected for preview" if preview else "Answered by"
            st.caption(f"{label} · {result.model}")
        show_log(result.events, expanded=expanded)


logging.basicConfig(level=logging.INFO)
st.set_page_config(
    page_title="EaseMed procurement chat",
    page_icon=":material/medical_services:",
    initial_sidebar_state="expanded",
)
st.title("Procurement chat")
turns = st.session_state.setdefault("turns", [])
history = st.session_state.setdefault("history", ())
if "active_quotation" not in st.session_state:
    st.session_state.active_quotation = st.session_state.get("validated_quotation", st.session_state.get("quotation", ""))

with st.sidebar:
    st.header("Configuration")
    mode = st.segmented_control(
        "Model", ["Auto", "Qwen", "Claude"], default="Auto", required=True,
        key="model", help="Auto selects a model for each request. A manual choice sets the first model to try.",
    )
    preview = st.toggle(
        "Preview route only", key="preview",
        help="Validate the request and see the routing decision without calling a model.",
    )
    st.button("Load sample", icon=":material/edit_note:", on_click=load_sample, key="load_sample")
    st.divider()
    st.button("New chat", icon=":material/add_comment:", on_click=new_chat, key="new_chat")

submission = st.chat_input(
    "Attach a quotation, paste text, or ask a question", key="question", submit_mode="disable",
    accept_file=True, file_type=FILE_TYPES, max_upload_size=MAX_UPLOAD_MB,
)
if not turns and not submission:
    st.write("Attach a PDF or Word quotation, or paste it here. Send it on its own to extract the medicine details.")

for index, (prior_question, prior_result, was_preview) in enumerate(turns):
    st.chat_message("user").text(prior_question)
    show_result(prior_result, preview=was_preview, expanded=not submission and index == len(turns) - 1)

if submission:
    question = submission.text
    attachment = None
    message = question
    if submission.files:
        upload = submission.files[0]
        attachment = (upload.name, upload.getvalue())
        message = f"Attached: {Path(upload.name).name}\n{question}".strip()
    st.chat_message("user").text(message)
    with st.spinner("Processing request…"):
        result = run_turn(
            question=question,
            quotation=st.session_state.active_quotation,
            mode=(mode or "Auto").lower(),
            preview=preview,
            attachment=attachment,
            history=history,
        )
    if result.quotation:
        if attachment or result.quotation != st.session_state.active_quotation:
            history = ()
        st.session_state.active_quotation = result.quotation
        if result.ok and result.model and not preview:
            history = (*history, (result.question, result.text))
        st.session_state.history = history[-MAX_HISTORY_TURNS:]
        result = replace(result, quotation="")
    turns.append((message, result, preview))
    show_result(result, preview=preview, expanded=True)

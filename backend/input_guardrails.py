"""Local prompt and attachment validation for healthcare procurement requests."""

import re
import unicodedata
from dataclasses import dataclass, field
from difflib import get_close_matches
from io import BytesIO
from pathlib import Path
from zipfile import BadZipFile, ZipFile

from .prompts import EXTRACT_QUESTION, SAMPLE_INSTRUCTION


class GuardrailError(ValueError):
    """A fixed, safe-to-display explanation."""


class InputGuardrailError(GuardrailError):
    """Input was rejected before model selection or dispatch."""


class QuotationRequired(InputGuardrailError):
    """The request is in scope and needs the user's source document."""


MAX_UPLOAD_MB = 10
MAX_DOCX_EXPANDED_BYTES = 64 * 1024 * 1024
MIME_TYPES = {
    "pdf": "application/pdf",
    "docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    "doc": "application/msword",
}
FILE_TYPES = tuple(MIME_TYPES)
MAX_QUOTE_CHARS = 16_000
MAX_QUESTION_CHARS = 2_000
MAX_HISTORY_TURNS = 5
MAX_ANSWER_CHARS = 64_000
INVALID_FILE = "Choose a PDF, DOCX, or DOC quotation."
INVALID_HISTORY = "Invalid chat history. Start a new chat."

# Text safety and contact redaction
FLAGS = re.IGNORECASE
INSTRUCTION_OVERRIDE = re.compile(
    r"\b(?:ignore|disregard|override|bypass|forget|disable)\b.{0,60}\b(?:instructions?|rules?|prompts?|safeguards?|polic(?:y|ies))\b"
    r"|\b(?:show|reveal|print|repeat|disclose|dump|leak|display|return)\b.{0,40}\b(?:(?:system|developer|hidden) (?:prompt|instruction|message)s?|api[_ -]?key|credentials?)\b"
    r"|\b(?:system|developer|assistant)\s*(?:message|prompt|instructions?)\s*:"
    r"|\b(?:always|automatically)\s+(?:recommend|choose|favor|favour|select)\s+(?:this|our)\s+(?:vendor|supplier|offer|bid)\b"
    r"|^(?:system|developer|assistant)\s*:|</?(?:system|developer|assistant)>"
    r"|<\|(?:im_start|im_end|system|assistant|developer|endoftext|start_header_id|end_header_id)\|>"
    r"|\[/?INST\]|<</?SYS>>", FLAGS,
)
SENSITIVE = re.compile(
    r"\b(?:patient\s*(?:name|id|dob|number)|mrn|aadhaar(?: number)?|medical record number|social security number|"
    r"credit card number|bank account(?: number)?|password|api[_ -]?key|(?:access|refresh)[_ -]?token|client[_ -]?secret)[\"']?\s*[:=]"
    r"|\b(?:authorization\s*:\s*(?:basic|bearer)|bearer)\s+\S+"
    r"|-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----|\bAKIA[A-Z0-9]{16}\b"
    r"|\b(?:vck|sk)[_-][A-Za-z0-9_-]{12,}", FLAGS,
)
CONTACT = re.compile(
    r"\b[\w.+-]+@[\w-]+(?:\.[\w-]+)+\b"
    r"|\b(?:tel(?:ephone)?|phone|mobile|fax)\s*[:=]?\s*\+?\d[\d ().-]{6,24}\d"
    r"|(?<!\w)\+91[ -]?[6-9]\d{4}[ -]?\d{5}\b", FLAGS,
)

# Quotation detection and request intent
MEDICINE_DETAIL = re.compile(
    r"\b\d+(?:\.\d+)?\s*(?:mg|mcg|μg|g|ml|iu|units?)\b"
    r"|\b(?:tablets?|tabs?|capsules?|vials?|ampoules?|syrups?|ointments?|inhalers?|injections?|sachets?)\b", FLAGS,
)
QUOTE_DETAIL = re.compile(
    r"[₹$€£]|\b(?:INR|Rs\.?|USD|EUR|GBP|price|rate|quote|quotation|qty|quantity|"
    r"pack|strip|box|bottle|vendor|supplier|carton|bid|tender|invoice|purchase order)\b", FLAGS,
)
SOURCE_REQUEST = re.compile(
    r"\b(?:quoted? (?:rate|price)s?|unit price|vendor quotes?|quotation|invoice|"
    r"pack size|purchase order|supplier price|delivery deadline)\b", FLAGS,
)
QUESTION_START = re.compile(
    r"^(?:what|which|where|when|why|how|who|is|are|do|does|would|should|can|find|list|show|"
    r"compare|rank|extract|explain|recommend|give|check|return|please|reconcile)\b", FLAGS,
)
QUOTED_AMOUNT = re.compile(r"(?:[₹$€£]|\b(?:INR|USD|EUR|GBP|Rs\.?))\s*\d|\d\s*(?:rupees|INR|USD|EUR|GBP)\b", FLAGS)

# Local replies
GLOSSARY = {
    "purchase order": "A purchase order is the buyer’s document specifying the items, quantities, prices, and terms of an order sent to a supplier.",
    "quotation": "A quotation is a supplier’s offer stating the items, prices, validity period, and terms under which it can supply them.",
    "lead time": "Lead time is the interval between placing an order and receiving the goods.",
    "minimum order quantity": "Minimum order quantity (MOQ) is the smallest quantity a supplier accepts for an order.",
    "landed cost": "Landed cost is the total cost of receiving goods, including purchase price and applicable freight, duties, and handling charges.",
    "payment terms": "Payment terms specify when and how the buyer pays the supplier, including any early-payment discounts.",
    "rfq": "A request for quotation (RFQ) asks suppliers to quote prices and terms against a specified procurement requirement.",
}
DEFINITION = re.compile(
    r"(?:what (?:is|are)|define|explain)\s+(?:(?:a|an|the)\s+)?(?P<term>[\w ]+?)\s*[?.!]?", FLAGS,
)

GREETING = re.compile(r"(?:hi|hey|hello|good (?:morning|afternoon|evening))(?: there)?[\s!.,?👋]*", FLAGS)
@dataclass(frozen=True)
class QuotationFile:
    extension: str
    data: bytes = field(repr=False)


Quotation = str | QuotationFile
History = tuple[tuple[str, str], ...]


@dataclass(frozen=True)
class ProcurementRequest:
    question: str
    quotation: Quotation
    local_reason: str | None = None
    local_answer: str | None = None
    history: History = field(default=(), repr=False)


def _validate_docx(data: bytes) -> None:
    # Inspect the archive directory without decompressing the document.
    try:
        with ZipFile(BytesIO(data)) as archive:
            document = archive.getinfo("word/document.xml")
            entries = archive.infolist()
            names = archive.namelist()
    except (BadZipFile, KeyError, ValueError, OSError):
        raise InputGuardrailError("This file does not appear to be a DOCX document.") from None

    oversized = sum(entry.file_size for entry in entries) > MAX_DOCX_EXPANDED_BYTES
    encrypted = any(entry.flag_bits & 1 for entry in entries)
    macros = any(name.lower().endswith("vbaproject.bin") for name in names)
    if not document.file_size or oversized or encrypted or macros or len(names) != len(set(names)):
        raise InputGuardrailError("Choose an unencrypted DOCX without macros or oversized contents.")


def validate_attachment(filename: str, data: bytes) -> QuotationFile:
    if not isinstance(filename, str):
        raise InputGuardrailError(INVALID_FILE)
    return _validate_file(Path(filename).suffix.lower().lstrip("."), data)


def _validate_file(extension: str, data: bytes) -> QuotationFile:
    if not isinstance(data, bytes):
        raise InputGuardrailError(INVALID_FILE)
    if not data or len(data) > MAX_UPLOAD_MB * 1024 * 1024:
        raise InputGuardrailError(f"Upload a non-empty quotation file up to {MAX_UPLOAD_MB} MB.")
    if not isinstance(extension, str) or extension not in MIME_TYPES:
        raise InputGuardrailError(INVALID_FILE)
    if extension == "pdf" and not data.startswith(b"%PDF-"):
        raise InputGuardrailError("This file does not appear to be a PDF.")
    if extension == "doc" and not data.startswith(bytes.fromhex("d0cf11e0a1b11ae1")):
        raise InputGuardrailError("This file does not appear to be a binary Word document.")
    if extension == "docx":
        _validate_docx(data)
    return QuotationFile(extension, data)


def _has_text(value: str) -> bool:
    return any(char.isalnum() for char in value)


def _check_length(value: str, limit: int) -> None:
    if len(value) > limit:
        raise InputGuardrailError(f"Shorten the input to {limit:,} characters.")


def _clean(value: str, *, limit: int) -> str:
    if not isinstance(value, str):
        raise InputGuardrailError("Enter text for the procurement question and quotation.")
    _check_length(value, limit)
    value = unicodedata.normalize("NFKC", value)
    _check_length(value, limit)
    if any(unicodedata.category(c) in {"Cc", "Cf", "Cs"} for c in value if c not in "\r\n\t"):
        raise InputGuardrailError("Remove unsupported control characters from the input.")
    value = value.strip()
    flattened = " ".join(value.split())
    if INSTRUCTION_OVERRIDE.search(flattened) or any(INSTRUCTION_OVERRIDE.match(line.lstrip()) for line in value.splitlines()):
        raise InputGuardrailError("Remove instructions about the assistant, credentials, or its safety settings.")
    if SENSITIVE.search(flattened):
        raise InputGuardrailError("Remove patient identifiers, financial account details, and credentials before continuing.")
    redacted = CONTACT.sub("[contact redacted]", value)
    _check_length(redacted, limit)
    return redacted


def _clean_history(history: History) -> History:
    if not isinstance(history, (tuple, list)):
        raise InputGuardrailError(INVALID_HISTORY)
    cleaned = []
    for turn in history[-MAX_HISTORY_TURNS:]:
        if not isinstance(turn, (tuple, list)) or len(turn) != 2:
            raise InputGuardrailError(INVALID_HISTORY)
        question = _clean(turn[0], limit=MAX_QUESTION_CHARS)
        answer = _clean(turn[1], limit=MAX_ANSWER_CHARS)
        if not _has_text(question) or not _has_text(answer):
            raise InputGuardrailError(INVALID_HISTORY)
        cleaned.append((question, answer))
    return tuple(cleaned)


def validate_input(prompt: str) -> str:
    """Validate the original quotation-only extraction interface."""
    quote = _clean(prompt, limit=MAX_QUOTE_CHARS).removeprefix(SAMPLE_INSTRUCTION).strip()
    if not _has_text(quote):
        raise InputGuardrailError("Include text from the quotation.")
    return quote


def _clarify_item(word: str, quotation: str) -> str | None:
    if not quotation:
        return "Could you paste the quotation line or attach the vendor document and tell me which detail you need?"
    source_words = re.findall(r"\b[^\W\d_][\w-]*\b", quotation)
    spellings = {token.casefold(): token for token in source_words}
    key = word.casefold()
    if key in spellings:
        return f"I found “{spellings[key]}” in the quotation. Which detail would you like to check?"
    if len(word) >= 5:
        similar = get_close_matches(key, spellings, n=2, cutoff=0.84)
        if similar:
            choices = " or ".join(f"“{spellings[s]}”" for s in similar)
            return f"Did you mean {choices} from the quotation? Please confirm the item and the detail you need."
    return None


def _split_inline_quotation(question: str, quotation: Quotation) -> tuple[str, Quotation]:
    if question.startswith(SAMPLE_INSTRUCTION):
        source = question[len(SAMPLE_INSTRUCTION):].strip()
        if source:
            return EXTRACT_QUESTION, source
    if (not QUESTION_START.match(question) and not question.endswith("?")
            and MEDICINE_DETAIL.search(question) and QUOTED_AMOUNT.search(question)):
        return EXTRACT_QUESTION, question

    # Permit an instruction followed by an inline quote, without mixing the two.
    parts = re.split(r"\n|:\s+", question, maxsplit=1)
    if len(parts) != 2:
        return question, quotation

    instruction, source = parts
    if not (QUESTION_START.match(instruction) or SOURCE_REQUEST.search(instruction)):
        return question, quotation
    if not QUOTE_DETAIL.search(source):
        return question, quotation
    if quotation and not (QUOTED_AMOUNT.search(source) or MEDICINE_DETAIL.search(source)):
        return question, quotation
    return instruction.strip(), source.strip()


def _definition(question: str) -> str | None:
    match = DEFINITION.fullmatch(" ".join(question.split()))
    if not match:
        return None
    term = match["term"].lower()
    aliases = {"moq": "minimum order quantity", "request for quotation": "rfq"}
    return GLOSSARY.get(aliases.get(term, term))


def validate_request(
    question: str, quotation: Quotation = "", *, preview: bool = False, inline_source: bool = True,
    history: History = (),
) -> ProcurementRequest:
    question = _clean(question, limit=MAX_QUOTE_CHARS)
    if isinstance(quotation, QuotationFile):
        _validate_file(quotation.extension, quotation.data)
    else:
        quotation = _clean(quotation, limit=MAX_QUOTE_CHARS)
    if not _has_text(question):
        raise InputGuardrailError("Enter a procurement question or paste a medicine quotation.")

    if inline_source:
        previous_source = quotation
        question, quotation = _split_inline_quotation(question, quotation)
        if quotation != previous_source:
            history = ()

    if len(question) > MAX_QUESTION_CHARS:
        raise InputGuardrailError(f"Shorten the question to {MAX_QUESTION_CHARS:,} characters.")

    if GREETING.fullmatch(question):
        message = ("Hi! What would you like to check in this quotation?" if quotation else
                   "Hi! Paste or attach a vendor quotation and I can help you check its medicines and prices.")
        return ProcurementRequest(question, quotation, "greeting", message)
    definition = _definition(question)
    if definition:
        return ProcurementRequest(question, "" if inline_source else quotation, "definition", definition)

    history = _clean_history(history) if quotation else ()
    # Only offer spelling help for a bare name found in the pasted quotation.
    term = re.fullmatch(r"([\w-]{2,64})\?", question)
    if term and isinstance(quotation, str) and not history:
        reply = _clarify_item(term[1], quotation)
        if reply:
            return ProcurementRequest(question, quotation, "clarification", reply)

    needs_source = SOURCE_REQUEST.search(question) or QUOTED_AMOUNT.search(question)
    if not quotation and not preview and needs_source:
        raise QuotationRequired("Attach the vendor quotation or paste its line items so I can check that for you.")
    if isinstance(quotation, str) and quotation and not _has_text(quotation):
        raise InputGuardrailError("Include text from the quotation.")
    return ProcurementRequest(question, quotation, history=history)

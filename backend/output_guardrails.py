"""Validate model-generated records and render only source-supported values."""

from __future__ import annotations

import json
import re
import unicodedata
from dataclasses import replace
from typing import TYPE_CHECKING, Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field

from .input_guardrails import (
    CONTACT, INSTRUCTION_OVERRIDE, MAX_ANSWER_CHARS, SENSITIVE, GuardrailError, QuotationFile, Quotation,
)

CLINICAL_REQUEST = re.compile(
    r"\b(?:diagnos(?:e|is)|prescrib(?:e|ing)|overdose|lethal dose)\b"
    r"|\b(?:how (?:many|much|often)|what (?:dose|dosage)|should (?:i|we)|can (?:i|we))\b.{0,70}\b(?:take|inject|swallow)\b"
    r"|\b(?:give|administer|inject|use)\b.{0,45}\b(?:my (?:baby|child|patient)|for (?:my|a) (?:fever|infection|symptoms?)|this patient)\b"
    r"|\b(?:treat(?:ment for)?|cure|dosage for|dose for|safe for)\s+(?:my|a patient|a child|children|pregnan\w*|an infant)\b",
    re.IGNORECASE,
)
ACTIVE_CONTENT = re.compile(
    r"<\s*/?\s*(?:script|iframe|object|embed|svg|img|form)\b|(?:javascript|vbscript)\s*:|data\s*:\s*text/html",
    re.IGNORECASE,
)
UNSAFE_PATTERNS = (CONTACT, SENSITIVE, INSTRUCTION_OVERRIDE, ACTIVE_CONTENT, CLINICAL_REQUEST)

if TYPE_CHECKING:
    from .llm import ModelResponse


class OutputGuardrailError(GuardrailError):
    """Withhold unsafe, ungrounded, or refused content without another attempt."""


class OutputFormatError(OutputGuardrailError):
    """A malformed answer that the alternate model can regenerate from safe input."""


class StrictRecord(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, str_strip_whitespace=True)


QuoteField = Annotated[str, Field(min_length=1, max_length=160)]
SourceLine = Annotated[str, Field(min_length=1, max_length=1_000)]


class MedicineItem(StrictRecord):
    medicine_name: QuoteField
    strength: QuoteField | None
    pack_size: QuoteField | None
    quoted_price: QuoteField | None
    source_line: SourceLine


class Extraction(StrictRecord):
    items: list[MedicineItem] = Field(max_length=100)


class PricePair(StrictRecord):
    first: QuoteField
    second: QuoteField


class EvidenceAnswer(StrictRecord):
    status: Literal["supported", "insufficient"]
    evidence: list[SourceLine] = Field(max_length=12)
    answer: SourceLine | None = None
    prices: PricePair | None = None


CURRENCY = r"(?:INR|USD|GBP|EUR|Rs\.?|₹|\$|£|€)"
STRENGTH = re.compile(r"\d[\d.,/ +%-]*\s*(?:mg|g|mcg|μg|µg|ml|iu|units?|mEq|%|mmol)\b|\d\s*%", re.I)
PACK = re.compile(
    r"(?:\b(?:strips?|packs?|packets?|boxes|box|vials?|tabs?|tablets?|caps?|capsules?|"
    r"amps?|ampoules?|bottles?|cartons?|sachets?|tubes?|pouches?|doses?|pens?|blisters?|kits?|ml|g)\b|\d\s*[x×]\s*\d)", re.I,
)


def _check_text(text: str) -> None:
    if any(unicodedata.category(c) in {"Cf", "Cs", "Cc"} for c in text if c not in "\n\r\t"):
        raise OutputGuardrailError("The model response contains unsupported control characters.")

    # Normalize only for screening. Evidence must match the original quotation.
    normalized = unicodedata.normalize("NFKC", text)
    flat = " ".join(normalized.split())
    if any(pattern.search(flat) for pattern in UNSAFE_PATTERNS):
        raise OutputGuardrailError("The model response failed the output safety check.")


def _safe_strings(value) -> None:
    if isinstance(value, dict):
        for key, content in value.items():
            _check_text(key + ":")
            _safe_strings(content)
    elif isinstance(value, list):
        for content in value:
            _safe_strings(content)
    elif isinstance(value, str):
        _check_text(value)
        if len(value.strip().splitlines()) > 1:
            raise OutputGuardrailError("Each answer field must come from a single quotation line.")


def _unique_keys(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise OutputFormatError("The response contains duplicate JSON keys.")
        result[key] = value
    return result


def _read(response: ModelResponse) -> Extraction | EvidenceAnswer:
    if not isinstance(response.text, str) or len(response.text) > MAX_ANSWER_CHARS:
        raise OutputGuardrailError("The model response failed the output size or type check.")
    # Screen before parsing so unsafe malformed responses cannot trigger a retry.
    _check_text(response.text)
    raw = response.text.strip()
    fenced = re.fullmatch(r"`{3}(?:json)?\s*\n(.*?)\n`{3}", raw, re.DOTALL | re.IGNORECASE)
    if fenced:
        raw = fenced.group(1).strip()
    if re.match(
        r"^(?:(?:sorry|i(?:’m|'m| am) sorry)[,.! ]+)?(?:i (?:cannot|can['’]t|will not|won['’]t|"
        r"am unable to)|i(?:’m|'m) unable to)\s+(?:assist|help|provide|comply|fulfi[l]{1,2}|answer)",
        raw, re.I,
    ):
        raise OutputGuardrailError("The provider withheld the answer for safety.")
    try:
        data = json.loads(raw, object_pairs_hook=_unique_keys)
        _safe_strings(data)
        if isinstance(data, dict) and "items" in data:
            return Extraction.model_validate(data)
        return EvidenceAnswer.model_validate(data)
    except GuardrailError:
        raise
    except (ValueError, RecursionError):
        raise OutputFormatError("The model returned an invalid procurement response format.") from None


def _quotation_lines(quote: str) -> set[str]:
    return {line.strip() for line in quote.splitlines() if line.strip()}


def _source_value_pattern(value: str) -> re.Pattern:
    return re.compile(r"(?<!\w)(?<!\d[.,])" + re.escape(value) + r"(?!\w|[.,]\d)")


def _grounded(value: str, source: str):
    match = _source_value_pattern(value).search(source)
    if not match or "[contact redacted]" in value.casefold():
        raise OutputGuardrailError("An answer field could not be verified against the quotation.")
    return match


QUOTED_PRICE = re.compile(
    rf"(?:{CURRENCY}\s*)?\d+(?:[,.]\d+)*(?:\s*{CURRENCY})?"
    r"(?:\s*(?:per\s+|/\s*)(?:\d+\s+)?\w+(?:\s+of\s+\d+\s+\w+)?)?", re.I,
)


def _check_price(value: str, match: re.Match) -> None:
    before = match.string[:match.start()].rstrip()
    after = match.string[match.end():].lstrip()
    missing_currency = re.search(r"(?<!\w)" + CURRENCY + r"$", before, re.I) or re.match(CURRENCY + r"(?!\w)", after, re.I)
    missing_basis = re.match(r"(?:per\s+\w+|/\s*\w+|of\s+\d+\s+\w+)", after, re.I)
    quantity = re.fullmatch(r"[\d.,]+", value) and re.match(r"(?:mg|mcg|ml|tablets?|capsules?)\b", after, re.I)
    missing_sign = match.string[:match.start()].endswith(("-", "−"))
    if not QUOTED_PRICE.fullmatch(value) or missing_currency or missing_basis or quantity or missing_sign:
        raise OutputGuardrailError("The quoted price is incomplete or missing its pricing basis.")


def _check_item(item: MedicineItem) -> None:
    fields = item.model_dump(exclude={"source_line"}, exclude_none=True)
    for name, value in fields.items():
        match = _grounded(value, item.source_line)
        if name == "quoted_price":
            _check_price(value, match)

    if not any(c.isalpha() for c in item.medicine_name) or re.fullmatch(CURRENCY, item.medicine_name, re.I):
        raise OutputGuardrailError("The medicine name is missing or invalid.")
    if item.strength and not STRENGTH.search(item.strength):
        raise OutputGuardrailError("The stated strength needs a source-supported unit.")
    if item.pack_size and not PACK.search(item.pack_size):
        raise OutputGuardrailError("The pack size needs a source-supported packaging unit.")


def validate_output(response: ModelResponse, *, quote: Quotation) -> ModelResponse:
    result = _read(response)
    if isinstance(result, EvidenceAnswer):
        return _render_answer(response, result, quote)
    extraction = result
    if not extraction.items:
        raise OutputGuardrailError("No supported medicine quotation could be extracted.")
    # Attachment evidence is transcribed by the model. Only text sources allow an independent line check.
    lines = None if isinstance(quote, QuotationFile) else _quotation_lines(quote)
    seen = set()
    for item in extraction.items:
        if lines is not None and item.source_line not in lines:
            raise OutputGuardrailError("The model cited a line missing from the quotation.")
        item_key = tuple(item.model_dump().values())
        if item_key in seen:
            raise OutputGuardrailError("The extraction contains duplicate items.")
        seen.add(item_key)
        _check_item(item)
    public_json = extraction.model_dump_json(exclude={"items": {"__all__": {"source_line"}}}, indent=2)
    return replace(response, text=public_json)


def _render_answer(response: ModelResponse, answer: EvidenceAnswer, quote: Quotation) -> ModelResponse:
    cited = answer.evidence
    if isinstance(quote, str) and not set(cited).issubset(_quotation_lines(quote)):
        raise OutputGuardrailError("The cited quotation evidence could not be verified.")
    if len(set(cited)) != len(cited) or any("[contact redacted]" in line.casefold() for line in cited):
        raise OutputGuardrailError("The cited quotation evidence could not be verified.")
    if answer.status == "insufficient":
        if answer.answer or answer.prices:
            raise OutputGuardrailError("The response claims an answer without sufficient evidence.")
        lead = "The supplied quotation does not establish the answer. Please provide the missing purchasing terms."
    else:
        if not cited:
            raise OutputGuardrailError("A procurement answer needs source evidence.")
        if answer.answer:
            if not any(answer.answer in line for line in cited):
                raise OutputGuardrailError("The answer is missing from the cited evidence.")
            pattern = _source_value_pattern(answer.answer)
            if not any(pattern.search(line) for line in cited):
                raise OutputGuardrailError("The answer does not match a complete source value.")
        lead = answer.answer or "Relevant quotation terms"
        if answer.prices:
            if len(cited) != 2:
                raise OutputGuardrailError("A comparison needs exactly two cited offers.")
            _grounded(answer.prices.first, cited[0])
            _grounded(answer.prices.second, cited[1])
            lead = "Quoted offers"
    return replace(response, text="\n\n".join([lead, *[line for line in cited if line != lead]]))

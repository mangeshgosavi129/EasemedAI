"""Shared text analyzer for training and predicting quotation complexity."""

import re
import unicodedata


WORDS = re.compile(r"(?u)\b\w\w+\b")

# These features describe the requested operation. Commercial terms such as
# "rebate" or "freight" appear in both classes and are insufficient on their own.
_INTENT_EXPRESSIONS = {
    "retrieve": r"\b(?:list|copy|read|return|extract|quote|display|show|print|transcribe|retrieve|pull|give me|look up|repeat)\b",
    "literal": r"\b(?:stated|written|printed|wording|recorded|labelled|labeled|explicitly|verbatim|as provided|as quoted|as shown|as supplied|as recorded)\b",
    "structure": r"\b(?:column|columns|table|csv|json|alphabeti[sz]e|transpose|reformat|format|blank|null)\b",
    "presence": r"\b(?:is there|does .{1,60}? mention|does .{1,60}? list|are there|appear|present|listed|include a|marked|label says|what does .{1,60}? say)\b",
    "direct_question": r"^(?:what|who|where|when|how many|how much|which (?:field|row|line|label|unit|currency|code|date))\b",
    "arithmetic": r"\b(?:add|divide|multiply|times|sum|subtotal|count|multiplied by)\b",
    "decision": r"\b(?:decide|recommend|suggest|select|choose|judge|assess|evaluat\w*|justify|should|prioriti[sz]e|prefer|advise|plan)\b",
    "comparative": r"\b(?:cheaper|cheapest|lowest|less expensive|more economical|economical|better|best|worth\w*|preferable|trade[ -]?offs?|break[ -]?even|rank\w*)\b",
    "reconciliation": r"\b(?:reconcil\w*|discrepan\w*|mismatch\w*|conflict\w*|contradict\w*|inconsisten\w*|disagree\w*|equivalent|duplicate|trace|recover|reconstruct|resolv\w*|investigat\w*)\b",
    "scenario": r"\b(?:would|could|if we|if the|if one|what happens|what if|given|despite|accounting for|taking .{1,60}? into account|under .{1,60}? constraint|once|after (?:applying|including|normalis\w*|normaliz\w*|allowing))\b",
    "choice_question": r"\bwhich\b.{0,75}?\b(?:costs? less|more economical|cheaper|lowest|saves?|better|best|should|meets?|satisf\w*|works? out)\b",
    "combined_decision": r"\b(?:then|and|before)\b.{0,45}?\b(?:recommend|decide|pick|rank|justify|evaluate|assess|compare|cheaper|optimal)\b",
    "synthesis": r"\b(?:forecast\w*|predict\w*|estimat\w*|impact|infer|derive|optimi[sz]\w*|minimi[sz]\w*|maximi[sz]\w*|allocat\w*|apportion\w*|normal[iozs]\w*|balanc(?:e|ing)|determine|risk|feasible|explain|why|work out)\b",
    "feasibility": (
        r"\b(?:can (?:we|our|this|that|both|the|one)|will (?:we|the|our|this)|"
        r"afford\w*|viable|feasible|suffic\w*|enough|satisf\w*|within (?:reach|budget)|"
        r"meet.{0,40}\b(?:need|deadline|requirement|constraint)|fit.{0,40}\bbudget)\b"
    ),
    "commercial_choice": (
        r"\b(?:offset|outweigh|pay for itself|stack up|makes? sense|value for money|"
        r"work(?:s)? better|least costly|better value|worth (?:taking|paying)|"
        r"which (?:deal|alternative|one|bid|option)|than (?:buying|keeping|paying))\b"
    ),
    "reported_opinion": (
        r"\b(?:recorded|printed|written|named|marked|stated|labelled|labeled|signed|already)"
        r"\b.{0,65}\b(?:recommen\w*|approv\w*|select\w*|prefer\w*|award\w*|pick|accept\w*)\b|"
        r"\b(?:recommendation|winner|preference|reason|decision|selection|comparison)"
        r"\b.{0,55}\b(?:recorded|written|printed|shown|already|note|field|column|letter)\b"
    ),
}
INTENT_PATTERNS = {name: re.compile(pattern) for name, pattern in _INTENT_EXPRESSIONS.items()}
NEGATED_TASK = re.compile(
    r"\b(?:do not|don't|no need to|without|skip|instead of|leave out)\s+"
    r"(?!just\b|only\b)(?:recommen\w*|infer\w*|reconcil\w*|rank\w*|"
    r"compar\w*|evaluat\w*|analy[sz]\w*|calculat\w*|decid\w*|"
    r"interpret\w*|the (?:analysis|evaluation))\b[^,;.!?]*?"
    r"(?=\b(?:but|instead|then|and instead)\b|[,;.!?]|$)"
)


def instruction_features(instruction: str) -> list[str]:
    """Return exactly the same sparse features for offline fitting and inference."""
    normalized = unicodedata.normalize("NFKC", instruction).casefold().replace("’", "'")
    normalized = NEGATED_TASK.sub(" ", normalized).strip()
    words = WORDS.findall(normalized)
    features = words + [f"{left} {right}" for left, right in zip(words, words[1:])]
    features.extend(f"intent:{name}" for name, pattern in INTENT_PATTERNS.items() if pattern.search(normalized))
    return features

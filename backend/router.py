import pickle
from dataclasses import dataclass
from enum import StrEnum
from functools import cache
from pathlib import Path

from . import config
from .request_logging import log_selection


CLASSIFIER_PATH = Path(__file__).resolve().with_name("routing_classifier.pkl")
DATA_DIR = CLASSIFIER_PATH.parent.parent / "data"


@cache
def _classifier():
    with CLASSIFIER_PATH.open("rb") as file:
        return pickle.load(file)


class Complexity(StrEnum):
    SIMPLE = "simple"
    COMPLEX = "complex"


def classify_instruction(instruction: str) -> Complexity:
    if not isinstance(instruction, str) or not instruction.strip():
        raise ValueError("Enter a procurement question to preview its route.")
    is_complex = _classifier().predict([instruction])[0]
    return Complexity.COMPLEX if is_complex else Complexity.SIMPLE


@dataclass(frozen=True)
class Route:
    primary: str
    fallback: str


@dataclass
class ModelRouter:
    open_model: str
    claude_model: str

    def route_query(self, instruction: str, *, mode: str = "auto", pdf: bool = False) -> Route:
        if pdf:
            primary = {"auto": config.PDF_MODEL, "qwen": self.open_model, "claude": self.claude_model}[mode]
            fallback = config.PDF_FALLBACK if primary == config.PDF_MODEL else config.PDF_MODEL
            log_selection(primary, fallback, "pdf" if mode == "auto" else "manual")
            return Route(primary, fallback)
        if mode == "auto":
            return self.select(classify_instruction(instruction))
        return self.select(Complexity.SIMPLE if mode == "qwen" else Complexity.COMPLEX, manual=True)

    def select(self, complexity: Complexity, *, manual: bool = False) -> Route:
        if complexity == Complexity.SIMPLE:
            route = Route(self.open_model, self.claude_model)
        else:
            route = Route(self.claude_model, self.open_model)
        log_selection(route.primary, route.fallback, "manual" if manual else complexity.value)
        return route

"""Question router classifying incoming queries into decision_tree, calculation, or lookup."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Literal

from app.rag.tree_evaluator import parse_loan_tree_inputs

RouteType = Literal["decision_tree", "calculation", "lookup"]

CALC_KEYWORDS = (
    "calculate",
    "compute",
    "evaluate",
    "predict",
    "price",
    "residual",
    "sigmoid",
    "posterior",
    "bayes",
    "gradient descent",
    "new weight",
    "learning rate",
    "accuracy",
    "precision",
    "recall",
    "specificity",
    "f1",
    "confusion matrix",
    "fitted line",
    "y_hat",
)

NUMBER_RE = re.compile(r"(?<!\d\.)\b\d+(?:\.\d+)?\b(?!\.\d)")


@dataclass(frozen=True)
class RouteDecision:
    """Routing decision for a user question."""

    route: RouteType
    tree_params: dict[str, Any] | None = None


def classify_question(question: str) -> RouteDecision:
    """Route question to deterministic tree evaluation, Python calculation, or grounded RAG lookup."""
    tree_params = parse_loan_tree_inputs(question)
    if tree_params is not None:
        return RouteDecision(route="decision_tree", tree_params=tree_params)

    q_lower = question.lower()
    has_number = bool(NUMBER_RE.search(q_lower))
    has_calc_kw = any(kw in q_lower for kw in CALC_KEYWORDS)

    # Avoid routing purely conceptual "what is Bayes' theorem?" questions without numbers
    if has_number and has_calc_kw:
        return RouteDecision(route="calculation")

    # Explicit house-price / residual queries with area/age numbers
    if has_number and ("m2" in q_lower or "m²" in q_lower or "years old" in q_lower or "aged" in q_lower):
        return RouteDecision(route="calculation")

    return RouteDecision(route="lookup")

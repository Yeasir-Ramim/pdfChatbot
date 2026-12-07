"""Deterministic evaluator for the Figure 7.1.1 loan approval decision tree (design doc §8).

Loads the structured decision tree from ``data/figure_descriptions.json`` (or falls back
to the verified textbook definition) and deterministically traces the path from root to leaf.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
FIG_DESC_PATH = ROOT_DIR / "data" / "figure_descriptions.json"

DEFAULT_LOAN_TREE: dict[str, Any] = {
    "question": "Income above 40k?",
    "feature": "income_above_40k",
    "threshold": 40000,
    "branches": {
        "no": {
            "question": "Has guarantor?",
            "feature": "has_guarantor",
            "branches": {
                "yes": {"leaf": "Approve"},
                "no": {"leaf": "Reject"},
            },
        },
        "yes": {
            "question": "Debt ratio above 0.45?",
            "feature": "debt_ratio_above_0_45",
            "threshold": 0.45,
            "branches": {
                "yes": {"leaf": "Reject"},
                "no": {"leaf": "Approve"},
            },
        },
    },
}


@dataclass(frozen=True)
class TreeEvaluationResult:
    """Result of evaluating Figure 7.1.1 loan decision tree."""

    decision: str | None
    path: list[str]
    missing_inputs: list[str]
    answer_text: str
    source_chunk_id: str = "fig_7_1_1"


def load_loan_tree(fig_desc_path: Path = FIG_DESC_PATH) -> dict[str, Any]:
    """Load structured decision tree for Figure 7.1.1 from figure_descriptions.json."""
    if fig_desc_path.exists():
        entries = json.loads(fig_desc_path.read_text(encoding="utf-8"))
        for entry in entries:
            if entry.get("id") == "fig_7_1_1" and "structured_tree" in entry:
                return entry["structured_tree"]
    return DEFAULT_LOAN_TREE


def evaluate_loan_tree(
    *,
    income: float | None = None,
    income_above_40k: bool | None = None,
    debt_ratio: float | None = None,
    debt_ratio_above_0_45: bool | None = None,
    has_guarantor: bool | None = None,
) -> TreeEvaluationResult:
    """Walk the Figure 7.1.1 decision tree deterministically and trace the path."""
    tree = load_loan_tree()
    path: list[str] = []

    if income_above_40k is None and income is not None:
        income_above_40k = income > float(tree.get("threshold", 40000))

    if income_above_40k is None:
        return TreeEvaluationResult(
            decision=None,
            path=path,
            missing_inputs=["income (whether income is above 40k)"],
            answer_text=(
                "To evaluate the Figure 7.1.1 loan decision tree, please specify whether "
                "income is above 40k."
            ),
        )

    if income_above_40k:
        inc_label = f"income ({income:g}) > 40k" if income is not None else "income > 40k"
        path.append(f"Income above 40k? -> yes ({inc_label})")
        if debt_ratio_above_0_45 is None and debt_ratio is not None:
            debt_ratio_above_0_45 = debt_ratio > 0.45
        if debt_ratio_above_0_45 is None:
            return TreeEvaluationResult(
                decision=None,
                path=path,
                missing_inputs=["debt_ratio (whether debt ratio is above 0.45)"],
                answer_text=(
                    "Income is above 40k, so the next check in Figure 7.1.1 is whether "
                    "the debt ratio is above 0.45. Please provide the debt ratio."
                ),
            )
        if debt_ratio_above_0_45:
            dr_label = f"debt ratio {debt_ratio:g} > 0.45" if debt_ratio is not None else "debt ratio > 0.45"
            path.append(f"Debt ratio above 0.45? -> yes ({dr_label})")
            decision = "Reject"
        else:
            dr_label = f"debt ratio {debt_ratio:g} <= 0.45" if debt_ratio is not None else "debt ratio <= 0.45"
            path.append(f"Debt ratio above 0.45? -> no ({dr_label})")
            decision = "Approve"
    else:
        inc_label = f"income ({income:g}) <= 40k" if income is not None else "income <= 40k"
        path.append(f"Income above 40k? -> no ({inc_label})")
        if has_guarantor is None:
            return TreeEvaluationResult(
                decision=None,
                path=path,
                missing_inputs=["has_guarantor (yes/no)"],
                answer_text=(
                    "Income is not above 40k, so the next check in Figure 7.1.1 is whether "
                    "the applicant has a guarantor (yes/no)."
                ),
            )
        if has_guarantor:
            path.append("Has guarantor? -> yes")
            decision = "Approve"
        else:
            path.append("Has guarantor? -> no")
            decision = "Reject"

    path.append(f"Outcome: {decision}")
    trace = " -> ".join(path)
    action_phrase = "No, reject the loan" if decision == "Reject" else "Yes, approve the loan"
    answer_text = f"{action_phrase}. Following Figure 7.1.1: {trace}."
    return TreeEvaluationResult(
        decision=decision,
        path=path,
        missing_inputs=[],
        answer_text=answer_text,
    )


def parse_loan_tree_inputs(question: str) -> dict[str, Any] | None:
    """Parse explicit loan tree query inputs from natural language text."""
    q = question.lower()
    if not any(kw in q for kw in ("loan", "tree", "guarantor", "debt ratio", "7.1.1")):
        return None
    if not any(kw in q for kw in ("income", "debt", "guarantor", "40k")):
        return None

    params: dict[str, Any] = {}

    # Income parsing
    if re.search(r"income\s+(?:is\s+)?(?:above|over|greater than|>)\s*40\s*k", q):
        params["income_above_40k"] = True
    elif re.search(r"income\s+(?:is\s+)?(?:below|under|not above|<=|less than)\s*40\s*k", q):
        params["income_above_40k"] = False
    else:
        m_inc = re.search(r"income(?:\s+of|\s+is|\s*=|:)?\s*\$?\s*(\d+(?:\.\d+)?)\s*(k)?", q)
        if m_inc:
            val = float(m_inc.group(1))
            if m_inc.group(2):
                val *= 1000.0
            params["income"] = val

    # Debt ratio parsing
    m_dr = re.search(r"debt(?:\s+ratio)?(?:\s+of|\s+is|\s*=|:)?\s*(\d+(?:\.\d+)?)", q)
    if re.search(r"debt\s+ratio\s+(?:is\s+)?(?:above|over|greater than|>)\s*0\.45", q):
        params["debt_ratio_above_0_45"] = True
    elif re.search(r"debt\s+ratio\s+(?:is\s+)?(?:below|under|not above|<=|less than)\s*0\.45", q):
        params["debt_ratio_above_0_45"] = False
    elif m_dr:
        params["debt_ratio"] = float(m_dr.group(1))

    # Guarantor parsing
    if re.search(r"(?:no|without|doesn't have|does not have)\s+(?:a\s+)?guarantor", q) or re.search(
        r"guarantor\s*[:=]\s*(?:no|false)", q
    ):
        params["has_guarantor"] = False
    elif re.search(r"(?:has|with)\s+(?:a\s+)?guarantor", q) or re.search(
        r"guarantor\s*[:=]\s*(?:yes|true)", q
    ):
        params["has_guarantor"] = True

    return params if params else None

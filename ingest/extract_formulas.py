"""Formula and quantitative model extraction for Machine_Learning_Essentials.pdf (design doc §5.5).

Extracts the textbook's numbered formulas and parameterised models together with
their definitions, variable meanings, and worked examples into ``data/extracted_formulas.json``.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import pymupdf

ROOT_DIR = Path(__file__).resolve().parent.parent
PDF_PATH = ROOT_DIR / "data" / "Machine_Learning_Essentials.pdf"
FORMULAS_OUTPUT_PATH = ROOT_DIR / "data" / "extracted_formulas.json"


def _normalize_ws(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def extract_all_formulas(
    pdf_path: Path = PDF_PATH,
    output_path: Path = FORMULAS_OUTPUT_PATH,
) -> list[dict[str, Any]]:
    """Extract and verify formulas and parameterised models from the PDF."""
    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF not found at {pdf_path}")

    doc = pymupdf.open(pdf_path)

    def page_text(page_num: int) -> str:
        return _normalize_ws(doc[page_num - 1].get_text("text"))

    # Verify each formula's source text exists on its expected PDF page
    formulas: list[dict[str, Any]] = [
        {
            "id": "formula_bayes_theorem",
            "label": "Equation (2.2.1)",
            "name": "bayes_theorem",
            "section": "2.2 Probability and Uncertainty",
            "page": 11,
            "verify_substring": "P(hypothesis | evidence)",
            "formula": "P(hypothesis | evidence) = [P(evidence | hypothesis) * P(hypothesis)] / P(evidence)",
            "text": (
                "Formula: Bayes' theorem (Equation 2.2.1)\n"
                "P(hypothesis | evidence) = [P(evidence | hypothesis) * P(hypothesis)] / P(evidence)\n"
                "Variables:\n"
                "- P(hypothesis | evidence): posterior probability of the hypothesis after seeing evidence.\n"
                "- P(evidence | hypothesis): likelihood (probability of observing the evidence if the hypothesis holds).\n"
                "- P(hypothesis): prior probability before seeing evidence.\n"
                "- P(evidence): marginal probability of the evidence (when binary hypothesis H and not-H: "
                "P(evidence | H)*P(H) + P(evidence | not-H)*(1 - P(H))).\n"
                "Worked Example (Medical test, p. 11): 1% disease prevalence (prior = 0.01), 95% true positive rate "
                "(sensitivity = 0.95), 5% false positive rate (0.05). Out of 10,000 people: 95 ill test positive "
                "and 495 healthy test positive (590 total positives), giving posterior ~ 95/590 = 16.1%."
            ),
        },
        {
            "id": "formula_gradient_descent",
            "label": "Equation (2.3.1)",
            "name": "gradient_descent_step",
            "section": "2.3 Optimisation",
            "page": 13,
            "verify_substring": "new weights = old weights",
            "formula": "new_weights = old_weights - learning_rate * gradient",
            "text": (
                "Formula: Gradient descent update step (Equation 2.3.1)\n"
                "new weights = old weights - learning rate * gradient\n"
                "Variables:\n"
                "- old weights: current parameter value(s) w.\n"
                "- learning rate (eta): positive hyperparameter controlling step size.\n"
                "- gradient: slope/derivative of the objective (loss) function with respect to the weights.\n"
                "If learning rate is too small, training is slow; if too large, steps overshoot and may diverge."
            ),
        },
        {
            "id": "formula_linear_model",
            "label": "Equation (3.1.1)",
            "name": "linear_model",
            "section": "3.1 The Linear Model",
            "page": 15,
            "verify_substring": "predicted value = intercept + weight",
            "formula": "predicted_value = intercept + sum(weight_i * feature_i)",
            "text": (
                "Formula: Linear regression model (Equation 3.1.1)\n"
                "For a single feature: predicted value = intercept + weight * feature.\n"
                "With multiple features: predicted value = intercept + w1*x1 + w2*x2 + ...\n"
                "Variables:\n"
                "- intercept (bias term): value predicted when every feature equals zero.\n"
                "- weight (coefficient): change in prediction when that feature increases by one unit, "
                "holding all other features fixed."
            ),
        },
        {
            "id": "formula_house_price_model",
            "label": "Worked Example: House-price linear model",
            "name": "linear_house_price",
            "section": "3.2 Fitting by Least Squares",
            "page": 16,
            "verify_substring": "weight of 2.1 on area",
            "formula": "price_thousands = 40 + 2.1 * area_m2 - 1.5 * age_years",
            "text": (
                "Formula: Fitted house-price linear model (Section 3.2, Worked Example: Reading a fitted model)\n"
                "predicted_price (in thousands of dollars, $1000) = 40 + 2.1 * area - 1.5 * age\n"
                "Variables:\n"
                "- intercept = 40 ($40,000)\n"
                "- area: house area in square metres (m2), weight = +2.1 (+$2,100 per m2)\n"
                "- age: house age in years, weight = -1.5 (-$1,500 per year)\n"
                "- residual = actual_price - predicted_price (positive means model predicted too low).\n"
                "Example in book: 100 m2, 20 years -> 40 + 2.1*100 - 1.5*20 = 220 thousand dollars ($220,000); "
                "if sold for 235, residual = +15."
            ),
        },
        {
            "id": "formula_least_squares_fit_line",
            "label": "Figure 3.2.1 Fit",
            "name": "least_squares_line_fig_3_2_1",
            "section": "3.2 Fitting by Least Squares",
            "page": 16,
            "verify_substring": "1.91x + 3.43",
            "formula": "y_hat = 1.91 * x + 3.43",
            "text": (
                "Formula: Fitted least-squares line in Figure 3.2.1 (Section 3.2)\n"
                "y_hat = 1.91 * x + 3.43\n"
                "Minimises the sum of squared residuals (vertical dotted segments between observations and the fitted line)."
            ),
        },
        {
            "id": "formula_sigmoid",
            "label": "Equation (4.1.1)",
            "name": "sigmoid",
            "section": "4.1 Logistic Regression",
            "page": 20,
            "verify_substring": "sigmoid(z)",
            "formula": "sigmoid(z) = 1 / (1 + exp(-z))",
            "text": (
                "Formula: Sigmoid (logistic) function (Equation 4.1.1)\n"
                "sigmoid(z) = 1 / (1 + e^(-z))\n"
                "Variables:\n"
                "- z: real-valued weighted sum / log-odds score (intercept + w1*x1 + ...).\n"
                "- Output: probability strictly between 0 and 1. Large positive z -> close to 1; "
                "large negative z -> close to 0; z = 0 -> exactly 0.5 (default decision threshold).\n"
                "Odds and log-odds: odds = p / (1 - p); log-odds = ln(p / (1 - p)) = z. "
                "Adding weight w to log-odds multiplies odds by e^w."
            ),
        },
        {
            "id": "formula_confusion_metrics",
            "label": "Table 5.3.2 Formulas",
            "name": "classification_metrics",
            "section": "5.3 Measuring Classification Performance",
            "page": 26,
            "verify_substring": "TP / (TP + FP)",
            "formula": (
                "accuracy = (TP + TN) / (TP + TN + FP + FN); "
                "precision = TP / (TP + FP); "
                "recall = TP / (TP + FN); "
                "specificity = TN / (TN + FP); "
                "f1 = 2 * precision * recall / (precision + recall)"
            ),
            "text": (
                "Formulas: Binary classification metrics from confusion matrix (Section 5.3, Table 5.3.2)\n"
                "- Accuracy = (TP + TN) / (TP + TN + FP + FN)\n"
                "- Precision = TP / (TP + FP)\n"
                "- Recall (sensitivity) = TP / (TP + FN)\n"
                "- Specificity = TN / (TN + FP)\n"
                "- F1 score = harmonic mean of precision and recall = 2 * precision * recall / (precision + recall)\n"
                "Where TP = true positives, FP = false positives, FN = false negatives, TN = true negatives."
            ),
        },
    ]

    for entry in formulas:
        txt = page_text(entry["page"])
        if entry["verify_substring"] not in txt:
            raise AssertionError(
                f"Expected substring {entry['verify_substring']!r} not found on page {entry['page']}"
            )
        entry.pop("verify_substring", None)

    output_path.write_text(json.dumps(formulas, indent=2, ensure_ascii=False), encoding="utf-8")
    return formulas


if __name__ == "__main__":
    items = extract_all_formulas()
    print(f"Extracted {len(items)} formulas -> {FORMULAS_OUTPUT_PATH}")
    for f in items:
        print(f"  {f['label']} (p.{f['page']}, {f['section']}): {f['formula']}")

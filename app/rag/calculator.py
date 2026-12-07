"""Safe Python formula registry and calculation engine (design doc §7).

Principle: the LLM selects the registered formula and extracts parameter values;
Python validates inputs and performs all arithmetic with no ``eval()``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from decimal import Decimal
from typing import Any, Callable


@dataclass(frozen=True)
class CalculationResult:
    """Result returned by a registered book formula."""

    formula_name: str
    value: Any
    working: str
    answer_text: str
    source_chunk_id: str


@dataclass(frozen=True)
class FormulaSpec:
    """Metadata and implementation for a single registered textbook formula."""

    name: str
    description: str
    formula_text: str
    source_chunk_id: str
    parameters: dict[str, str]
    fn: Callable[[dict[str, Any]], CalculationResult]


def _to_decimal(val: Any, name: str) -> Decimal:
    if isinstance(val, bool) or val is None:
        raise ValueError(f"Parameter '{name}' must be numeric, got {val!r}")
    try:
        return Decimal(str(val))
    except Exception as exc:
        raise ValueError(f"Parameter '{name}' must be numeric, got {val!r}") from exc


def _to_float(val: Any, name: str) -> float:
    if isinstance(val, bool) or val is None:
        raise ValueError(f"Parameter '{name}' must be numeric, got {val!r}")
    try:
        num = float(val)
    except Exception as exc:
        raise ValueError(f"Parameter '{name}' must be numeric, got {val!r}") from exc
    if math.isnan(num) or math.isinf(num):
        raise ValueError(f"Parameter '{name}' must be finite, got {val!r}")
    return num


def _fmt_dec(d: Decimal) -> str:
    norm = d.normalize()
    s = format(norm, "f")
    if "." in s:
        s = s.rstrip("0").rstrip(".")
    return s


def _calc_house_price(params: dict[str, Any]) -> CalculationResult:
    area = _to_decimal(params.get("area"), "area")
    age = _to_decimal(params.get("age"), "age")
    if area <= 0:
        raise ValueError("area must be positive (square metres)")
    if age < 0:
        raise ValueError("age cannot be negative (years)")

    price_k = Decimal("40") + Decimal("2.1") * area - Decimal("1.5") * age
    dollars = price_k * Decimal("1000")
    area_s = _fmt_dec(area)
    age_s = _fmt_dec(age)
    price_k_s = _fmt_dec(price_k)
    dollars_fmt = f"${dollars:,.0f}" if dollars == dollars.to_integral_value() else f"${dollars:,.2f}"

    working = (
        f"price ($1000) = 40 + 2.1 * area - 1.5 * age "
        f"= 40 + 2.1 * {area_s} - 1.5 * {age_s} "
        f"= {price_k_s} thousand dollars ({dollars_fmt})"
    )
    answer = (
        f"Using the book's fitted house-price linear model (`40 + 2.1 * area - 1.5 * age` in $1000s): "
        f"`40 + 2.1 × {area_s} − 1.5 × {age_s} = {price_k_s}` thousand dollars, or **{dollars_fmt}**."
    )
    return CalculationResult(
        formula_name="linear_house_price",
        value=float(dollars),
        working=working,
        answer_text=answer,
        source_chunk_id="formula_house_price_model",
    )


def _calc_house_price_residual(params: dict[str, Any]) -> CalculationResult:
    area = _to_decimal(params.get("area"), "area")
    age = _to_decimal(params.get("age"), "age")
    actual = _to_decimal(params.get("actual_price_thousands"), "actual_price_thousands")
    if area <= 0 or age < 0:
        raise ValueError("area must be > 0 and age >= 0")

    predicted = Decimal("40") + Decimal("2.1") * area - Decimal("1.5") * age
    residual = actual - predicted
    pred_s = _fmt_dec(predicted)
    res_s = _fmt_dec(residual)
    sign = "+" if residual > 0 else ""
    working = (
        f"predicted = 40 + 2.1*{_fmt_dec(area)} - 1.5*{_fmt_dec(age)} = {pred_s}; "
        f"residual = actual - predicted = {_fmt_dec(actual)} - {pred_s} = {sign}{res_s}"
    )
    answer = (
        f"Predicted price is {pred_s} ($1000s), so the residual is "
        f"`{_fmt_dec(actual)} - {pred_s} = {sign}{res_s}` ($1000s)."
    )
    return CalculationResult(
        formula_name="house_price_residual",
        value=float(residual),
        working=working,
        answer_text=answer,
        source_chunk_id="formula_house_price_model",
    )


def _calc_linear_model(params: dict[str, Any]) -> CalculationResult:
    intercept = _to_decimal(params.get("intercept"), "intercept")
    weight = _to_decimal(params.get("weight"), "weight")
    feature = _to_decimal(params.get("feature"), "feature")
    result = intercept + weight * feature
    res_s = _fmt_dec(result)
    working = (
        f"predicted_value = intercept + weight * feature = "
        f"{_fmt_dec(intercept)} + {_fmt_dec(weight)} * {_fmt_dec(feature)} = {res_s}"
    )
    answer = f"Using Equation (3.1.1) (`intercept + weight * feature`): `{_fmt_dec(intercept)} + {_fmt_dec(weight)} × {_fmt_dec(feature)} = {res_s}`."
    return CalculationResult(
        formula_name="linear_model",
        value=float(result),
        working=working,
        answer_text=answer,
        source_chunk_id="formula_linear_model",
    )


def _calc_fig_3_2_1_fit(params: dict[str, Any]) -> CalculationResult:
    x = _to_decimal(params.get("x"), "x")
    y_hat = Decimal("1.91") * x + Decimal("3.43")
    y_s = _fmt_dec(y_hat)
    working = f"y_hat = 1.91 * {_fmt_dec(x)} + 3.43 = {y_s}"
    answer = f"Using the fitted line in Figure 3.2.1 (`y_hat = 1.91x + 3.43`): `1.91 × {_fmt_dec(x)} + 3.43 = {y_s}`."
    return CalculationResult(
        formula_name="least_squares_line_fig_3_2_1",
        value=float(y_hat),
        working=working,
        answer_text=answer,
        source_chunk_id="formula_least_squares_fit_line",
    )


def _calc_sigmoid(params: dict[str, Any]) -> CalculationResult:
    z = _to_float(params.get("z"), "z")
    # Numerically stable sigmoid
    if z >= 0:
        prob = 1.0 / (1.0 + math.exp(-z))
    else:
        ez = math.exp(z)
        prob = ez / (1.0 + ez)
    working = f"sigmoid({z:g}) = 1 / (1 + exp(-({z:g}))) = {prob:.6f}"
    answer = f"Using Equation (4.1.1) (`sigmoid(z) = 1 / (1 + e^-z)`): `sigmoid({z:g}) = {prob:.6f}` ({prob * 100:.2f}%)."
    return CalculationResult(
        formula_name="sigmoid",
        value=prob,
        working=working,
        answer_text=answer,
        source_chunk_id="formula_sigmoid",
    )


def _calc_bayes_theorem(params: dict[str, Any]) -> CalculationResult:
    prior = _to_float(params.get("prior"), "prior")
    likelihood = _to_float(params.get("likelihood"), "likelihood")
    if not (0.0 <= prior <= 1.0 and 0.0 <= likelihood <= 1.0):
        raise ValueError("prior and likelihood must be probabilities in [0, 1]")

    if params.get("evidence_prob") is not None:
        p_evidence = _to_float(params.get("evidence_prob"), "evidence_prob")
        ev_expr = f"{p_evidence:g}"
    elif params.get("false_positive_rate") is not None:
        fpr = _to_float(params.get("false_positive_rate"), "false_positive_rate")
        if not (0.0 <= fpr <= 1.0):
            raise ValueError("false_positive_rate must be in [0, 1]")
        p_evidence = likelihood * prior + fpr * (1.0 - prior)
        ev_expr = f"({likelihood:g} * {prior:g} + {fpr:g} * {1.0 - prior:g}) = {p_evidence:.6f}"
    else:
        raise ValueError("Provide either 'evidence_prob' P(E) or 'false_positive_rate' P(E | not H)")

    if p_evidence <= 0.0:
        raise ValueError("P(evidence) must be > 0")
    posterior = (likelihood * prior) / p_evidence
    working = (
        f"P(H | E) = P(E | H) * P(H) / P(E) = ({likelihood:g} * {prior:g}) / {ev_expr} = {posterior:.6f}"
    )
    answer = (
        f"Using Bayes' theorem (Equation 2.2.1): `({likelihood:g} × {prior:g}) / {p_evidence:.6g} = "
        f"{posterior:.6f}` ({posterior * 100:.2f}%)."
    )
    return CalculationResult(
        formula_name="bayes_theorem",
        value=posterior,
        working=working,
        answer_text=answer,
        source_chunk_id="formula_bayes_theorem",
    )


def _calc_gradient_descent_step(params: dict[str, Any]) -> CalculationResult:
    lr = _to_decimal(params.get("learning_rate"), "learning_rate")
    if lr <= 0:
        raise ValueError("learning_rate must be positive")
    old_w_raw = params.get("old_weights")
    grad_raw = params.get("gradient")

    if isinstance(old_w_raw, list) and isinstance(grad_raw, list):
        if len(old_w_raw) != len(grad_raw) or not old_w_raw:
            raise ValueError("old_weights and gradient lists must have equal non-zero length")
        old_vec = [_to_decimal(v, "old_weights") for v in old_w_raw]
        grad_vec = [_to_decimal(v, "gradient") for v in grad_raw]
        new_vec = [w - lr * g for w, g in zip(old_vec, grad_vec)]
        new_floats = [float(v) for v in new_vec]
        new_strs = [_fmt_dec(v) for v in new_vec]
        working = f"new_weights = {[_fmt_dec(v) for v in old_vec]} - {_fmt_dec(lr)} * {[_fmt_dec(v) for v in grad_vec]} = {new_strs}"
        answer = f"Using Equation (2.3.1) (`new weights = old weights - learning rate * gradient`): `[{', '.join(new_strs)}]`."
        return CalculationResult(
            formula_name="gradient_descent_step",
            value=new_floats,
            working=working,
            answer_text=answer,
            source_chunk_id="formula_gradient_descent",
        )

    old_w = _to_decimal(old_w_raw, "old_weights")
    grad = _to_decimal(grad_raw, "gradient")
    new_w = old_w - lr * grad
    new_s = _fmt_dec(new_w)
    working = f"new_weights = {_fmt_dec(old_w)} - {_fmt_dec(lr)} * {_fmt_dec(grad)} = {new_s}"
    answer = f"Using Equation (2.3.1) (`new weights = old weights - learning rate * gradient`): `{_fmt_dec(old_w)} − {_fmt_dec(lr)} × {_fmt_dec(grad)} = {new_s}`."
    return CalculationResult(
        formula_name="gradient_descent_step",
        value=float(new_w),
        working=working,
        answer_text=answer,
        source_chunk_id="formula_gradient_descent",
    )


def _calc_classification_metrics(params: dict[str, Any]) -> CalculationResult:
    tp = _to_float(params.get("tp"), "tp")
    fp = _to_float(params.get("fp"), "fp")
    fn = _to_float(params.get("fn"), "fn")
    tn = _to_float(params.get("tn"), "tn")
    if min(tp, fp, fn, tn) < 0:
        raise ValueError("Confusion matrix counts (tp, fp, fn, tn) must be non-negative")
    total = tp + fp + fn + tn
    if total <= 0:
        raise ValueError("Total count must be positive")

    accuracy = (tp + tn) / total
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

    metrics = {
        "accuracy": round(accuracy, 6),
        "precision": round(precision, 6),
        "recall": round(recall, 6),
        "specificity": round(specificity, 6),
        "f1": round(f1, 6),
    }
    working = (
        f"total={total:g}; accuracy=({tp:g}+{tn:g})/{total:g}={accuracy:.4f}; "
        f"precision={tp:g}/({tp:g}+{fp:g})={precision:.4f}; "
        f"recall={tp:g}/({tp:g}+{fn:g})={recall:.4f}; "
        f"specificity={tn:g}/({tn:g}+{fp:g})={specificity:.4f}; "
        f"f1=2*{precision:.4f}*{recall:.4f}/({precision:.4f}+{recall:.4f})={f1:.4f}"
    )
    answer = (
        f"Using Table 5.3.2 formulas: Accuracy = {accuracy:.4f} ({accuracy*100:.2f}%), "
        f"Precision = {precision:.4f} ({precision*100:.2f}%), "
        f"Recall = {recall:.4f} ({recall*100:.2f}%), "
        f"Specificity = {specificity:.4f} ({specificity*100:.2f}%), "
        f"F1 = {f1:.4f} ({f1*100:.2f}%)."
    )
    return CalculationResult(
        formula_name="classification_metrics",
        value=metrics,
        working=working,
        answer_text=answer,
        source_chunk_id="formula_confusion_metrics",
    )


FORMULA_REGISTRY: dict[str, FormulaSpec] = {
    "linear_house_price": FormulaSpec(
        name="linear_house_price",
        description="Predict house price (in $1000s and dollars) from area (m^2) and age (years) using the fitted model in Section 3.2.",
        formula_text="price ($1000) = 40 + 2.1 * area - 1.5 * age",
        source_chunk_id="formula_house_price_model",
        parameters={"area": "number (m^2, > 0)", "age": "number (years, >= 0)"},
        fn=_calc_house_price,
    ),
    "house_price_residual": FormulaSpec(
        name="house_price_residual",
        description="Compute residual = actual_price - predicted_price for the Section 3.2 house-price model (in $1000s).",
        formula_text="residual = actual_price_thousands - (40 + 2.1 * area - 1.5 * age)",
        source_chunk_id="formula_house_price_model",
        parameters={
            "area": "number (m^2)",
            "age": "number (years)",
            "actual_price_thousands": "number ($1000s)",
        },
        fn=_calc_house_price_residual,
    ),
    "linear_model": FormulaSpec(
        name="linear_model",
        description="Single-feature linear regression prediction (Equation 3.1.1).",
        formula_text="predicted_value = intercept + weight * feature",
        source_chunk_id="formula_linear_model",
        parameters={"intercept": "number", "weight": "number", "feature": "number"},
        fn=_calc_linear_model,
    ),
    "least_squares_line_fig_3_2_1": FormulaSpec(
        name="least_squares_line_fig_3_2_1",
        description="Evaluate the fitted least-squares line shown in Figure 3.2.1.",
        formula_text="y_hat = 1.91 * x + 3.43",
        source_chunk_id="formula_least_squares_fit_line",
        parameters={"x": "number"},
        fn=_calc_fig_3_2_1_fit,
    ),
    "sigmoid": FormulaSpec(
        name="sigmoid",
        description="Compute logistic sigmoid probability from linear score z (Equation 4.1.1).",
        formula_text="sigmoid(z) = 1 / (1 + exp(-z))",
        source_chunk_id="formula_sigmoid",
        parameters={"z": "number"},
        fn=_calc_sigmoid,
    ),
    "bayes_theorem": FormulaSpec(
        name="bayes_theorem",
        description="Compute posterior probability P(H|E) using Bayes' theorem (Equation 2.2.1).",
        formula_text="P(H|E) = P(E|H) * P(H) / P(E)",
        source_chunk_id="formula_bayes_theorem",
        parameters={
            "prior": "number in [0,1] P(H)",
            "likelihood": "number in [0,1] P(E|H)",
            "evidence_prob": "optional number in (0,1] P(E)",
            "false_positive_rate": "optional number in [0,1] P(E|not H) used to compute P(E) when evidence_prob is omitted",
        },
        fn=_calc_bayes_theorem,
    ),
    "gradient_descent_step": FormulaSpec(
        name="gradient_descent_step",
        description="Perform one gradient descent parameter update step (Equation 2.3.1).",
        formula_text="new_weights = old_weights - learning_rate * gradient",
        source_chunk_id="formula_gradient_descent",
        parameters={
            "old_weights": "number or list of numbers",
            "learning_rate": "positive number",
            "gradient": "number or list of numbers",
        },
        fn=_calc_gradient_descent_step,
    ),
    "classification_metrics": FormulaSpec(
        name="classification_metrics",
        description="Compute accuracy, precision, recall, specificity, and F1 from confusion matrix counts (Table 5.3.2).",
        formula_text="accuracy=(TP+TN)/all; precision=TP/(TP+FP); recall=TP/(TP+FN); specificity=TN/(TN+FP); F1=2PR/(P+R)",
        source_chunk_id="formula_confusion_metrics",
        parameters={"tp": "number", "fp": "number", "fn": "number", "tn": "number"},
        fn=_calc_classification_metrics,
    ),
}


def get_registry_schema() -> list[dict[str, Any]]:
    """Return JSON-serializable schema of all registered formulas for LLM routing."""
    return [
        {
            "formula": spec.name,
            "description": spec.description,
            "formula_text": spec.formula_text,
            "parameters": spec.parameters,
        }
        for spec in FORMULA_REGISTRY.values()
    ]


def execute_formula(formula_name: str, params: dict[str, Any]) -> CalculationResult:
    """Validate and execute a registered formula by name (never uses eval)."""
    spec = FORMULA_REGISTRY.get(formula_name)
    if spec is None:
        raise KeyError(f"Unknown formula '{formula_name}'. Available: {sorted(FORMULA_REGISTRY)}")
    return spec.fn(params)

"""Unit tests for the safe Python calculator registry and loan tree evaluator."""

import pytest

from app.rag.calculator import execute_formula, get_registry_schema
from app.rag.tree_evaluator import evaluate_loan_tree, parse_loan_tree_inputs


def test_house_price_mr_x_example():
    res = execute_formula("linear_house_price", {"area": 70, "age": 5})
    assert res.value == pytest.approx(179500.0)
    assert "179,500" in res.answer_text
    assert "179.5" in res.answer_text
    assert res.source_chunk_id == "formula_house_price_model"


def test_house_price_book_worked_example():
    res = execute_formula("linear_house_price", {"area": 100, "age": 20})
    assert res.value == pytest.approx(220000.0)
    res_resid = execute_formula(
        "house_price_residual",
        {"area": 100, "age": 20, "actual_price_thousands": 235},
    )
    assert res_resid.value == pytest.approx(15.0)


def test_sigmoid_and_bayes_and_gd_and_metrics():
    assert execute_formula("sigmoid", {"z": 0}).value == pytest.approx(0.5)
    assert execute_formula("sigmoid", {"z": 2}).value == pytest.approx(0.880797, rel=1e-4)

    bayes = execute_formula(
        "bayes_theorem",
        {"prior": 0.01, "likelihood": 0.95, "false_positive_rate": 0.05},
    )
    assert bayes.value == pytest.approx(0.0095 / (0.0095 + 0.0495), rel=1e-5)

    gd = execute_formula(
        "gradient_descent_step",
        {"old_weights": 2.0, "learning_rate": 0.1, "gradient": 5.0},
    )
    assert gd.value == pytest.approx(1.5)

    metrics = execute_formula(
        "classification_metrics",
        {"tp": 80, "fp": 40, "fn": 20, "tn": 9860},
    )
    assert metrics.value["accuracy"] == pytest.approx(0.994)
    assert metrics.value["precision"] == pytest.approx(80 / 120, rel=1e-4)
    assert metrics.value["recall"] == pytest.approx(0.8)


def test_calculator_validation_and_unknown_formula():
    with pytest.raises(ValueError):
        execute_formula("linear_house_price", {"area": -10, "age": 5})
    with pytest.raises(KeyError):
        execute_formula("not_a_real_formula", {"x": 1})
    schema = get_registry_schema()
    assert len(schema) >= 8


def test_loan_tree_all_paths():
    # Mr. X question: income above 40k, debt ratio 0.5 -> Reject
    parsed = parse_loan_tree_inputs("Loan tree: income above 40k, debt ratio 0.5. Approve?")
    assert parsed is not None
    res = evaluate_loan_tree(**parsed)
    assert res.decision == "Reject"
    assert res.missing_inputs == []
    assert "Debt ratio above 0.45?" in " ".join(res.path)

    # Income > 40k, debt ratio <= 0.45 -> Approve
    assert evaluate_loan_tree(income=55000, debt_ratio=0.3).decision == "Approve"
    # Income <= 40k, has guarantor -> Approve
    assert evaluate_loan_tree(income=30000, has_guarantor=True).decision == "Approve"
    # Income <= 40k, no guarantor -> Reject
    assert evaluate_loan_tree(income=30000, has_guarantor=False).decision == "Reject"
    # Missing required branch input -> does not guess
    missing = evaluate_loan_tree(income=30000)
    assert missing.decision is None
    assert len(missing.missing_inputs) == 1

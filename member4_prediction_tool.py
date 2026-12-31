"""
Member 4: Connect the saved loan-risk classifier to a LangChain agent.

Expected saved model:
    models/loan_risk_model.joblib

The model must be the fitted scikit-learn estimator/pipeline supplied by Member 3.
Training feature order:
    age, income, loan_amount, credit_score, employment_years,
    num_dependants, debt_ratio
"""

from __future__ import annotations

import json
import os
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any, Mapping

import joblib
import pandas as pd


BASE_DIR = Path(__file__).resolve().parent
DEFAULT_MODEL_PATH = BASE_DIR / "models" / "loan_risk_model.joblib"

# Keep this order identical to the order Member 3 used when fitting the model.
FEATURE_ORDER = [
    "age",
    "income",
    "loan_amount",
    "credit_score",
    "employment_years",
    "num_dependants",
    "debt_ratio",
]

CASE_FIELDS = [
    "age",
    "income",
    "loan_amount",
    "credit_score",
    "employment_years",
    "num_dependants",
]

TOOL_NAME = "predict_current_case"


def _as_whole_number(name: str, value: Any) -> int:
    """Accept an integer or an integer-like string; reject decimals and booleans."""
    if isinstance(value, bool) or value is None:
        raise ValueError(f"{name} must be a whole number.")

    try:
        number = Decimal(str(value).strip())
    except (InvalidOperation, ValueError):
        raise ValueError(f"{name} must be a whole number.") from None

    if not number.is_finite() or number != number.to_integral_value():
        raise ValueError(f"{name} must be a whole number.")

    return int(number)


def validate_case(case: Mapping[str, Any]) -> dict[str, int]:
    """Validate and return the six allowed fictional case inputs."""
    if not isinstance(case, Mapping):
        raise ValueError("The current case must be a dictionary of six numeric fields.")

    missing = [field for field in CASE_FIELDS if field not in case]
    if missing:
        raise ValueError("Missing case field(s): " + ", ".join(missing))

    cleaned = {field: _as_whole_number(field, case[field]) for field in CASE_FIELDS}

    if cleaned["age"] <= 0:
        raise ValueError("Age must be a positive whole number.")
    if cleaned["income"] <= 0:
        raise ValueError("Monthly income must be greater than zero.")
    if cleaned["loan_amount"] <= 0:
        raise ValueError("Requested loan amount must be greater than zero.")
    if not 300 <= cleaned["credit_score"] <= 850:
        raise ValueError("Credit score must be a whole number from 300 to 850.")
    if cleaned["employment_years"] < 0:
        raise ValueError("Employment years cannot be negative.")
    if cleaned["num_dependants"] < 0:
        raise ValueError("Number of dependants cannot be negative.")
    if cleaned["employment_years"] > cleaned["age"]:
        raise ValueError("Employment years cannot exceed age.")

    return cleaned


def calculate_debt_ratio(case: Mapping[str, Any]) -> float:
    """Calculate requested amount / (12 × monthly income), rounded to 3 decimals."""
    clean = validate_case(case)
    return round(clean["loan_amount"] / (12 * clean["income"]), 3)


def resolve_model_path(model_path: str | Path | None = None) -> Path:
    """Use an explicit path, LOAN_MODEL_PATH, or the standard models/ path."""
    if model_path is not None:
        return Path(model_path).expanduser().resolve()

    configured = os.getenv("LOAN_MODEL_PATH", "").strip()
    if configured:
        path = Path(configured).expanduser()
        if not path.is_absolute():
            path = BASE_DIR / path
        return path.resolve()

    return DEFAULT_MODEL_PATH.resolve()


def load_saved_model(model_path: str | Path | None = None):
    """Load the trusted fitted model supplied by Member 3."""
    path = resolve_model_path(model_path)
    if not path.is_file():
        raise FileNotFoundError(
            f"Saved classifier not found: {path}\n"
            "Ask Member 3 for the fitted .joblib model and place it at "
            "models/loan_risk_model.joblib, or set LOAN_MODEL_PATH."
        )

    model = joblib.load(path)
    if not hasattr(model, "predict"):
        raise TypeError("The saved model does not provide a predict() method.")

    # When sklearn recorded column names, check the training/prediction order.
    learned_names = getattr(model, "feature_names_in_", None)
    if learned_names is not None and list(learned_names) != FEATURE_ORDER:
        raise ValueError(
            "Saved model feature order does not match the challenge requirement.\n"
            f"Expected: {FEATURE_ORDER}\n"
            f"Model has: {list(learned_names)}"
        )

    return model, path


def predict_case(
    case: Mapping[str, Any],
    model_path: str | Path | None = None,
) -> dict[str, Any]:
    """Run the saved classifier using the validated six inputs plus debt_ratio."""
    clean = validate_case(case)
    debt_ratio = round(clean["loan_amount"] / (12 * clean["income"]), 3)

    feature_values = {
        "age": clean["age"],
        "income": clean["income"],
        "loan_amount": clean["loan_amount"],
        "credit_score": clean["credit_score"],
        "employment_years": clean["employment_years"],
        "num_dependants": clean["num_dependants"],
        "debt_ratio": debt_ratio,
    }

    # A one-row DataFrame preserves the exact feature names and order.
    features = pd.DataFrame(
        [[feature_values[name] for name in FEATURE_ORDER]],
        columns=FEATURE_ORDER,
    )

    model, resolved_path = load_saved_model(model_path)
    prediction = int(model.predict(features)[0])

    if prediction not in (0, 1):
        raise ValueError(
            f"Classifier returned unexpected class {prediction}; expected 0 or 1."
        )

    return {
        "tool": TOOL_NAME,
        "model_file": resolved_path.name,
        "feature_order": FEATURE_ORDER,
        "case_inputs": clean,
        "debt_ratio": debt_ratio,
        "model_features": feature_values,
        "prediction": prediction,
        "class_meaning": (
            "higher risk estimate" if prediction == 1
            else "lower risk estimate"
        ),
        "notice": (
            "Educational model output only. This is not a lending decision, "
            "loan approval, rejection, eligibility check, or probability of default."
        ),
    }


def create_prediction_tool(
    current_case: Mapping[str, Any],
    model_path: str | Path | None = None,
):
    """
    Create a no-argument LangChain tool bound to the current valid case.

    Re-create this tool whenever the terminal app replaces or clears the case.
    The LLM cannot alter the six numbers because the tool takes no case arguments.
    """
    bound_case = validate_case(current_case)

    try:
        from langchain.tools import tool
    except ImportError as exc:
        raise ImportError(
            "LangChain is required for agent integration. "
            "Install it with: python -m pip install langchain"
        ) from exc

    @tool(TOOL_NAME)
    def predict_current_case() -> str:
        """Run the team's saved loan-risk classifier on the currently active fictional case.
        Use this tool whenever the user asks to run or check the model.
        Do not invent a prediction or change the case values."""
        result = predict_case(bound_case, model_path=model_path)
        return json.dumps(result, ensure_ascii=False)

    return predict_current_case


if __name__ == "__main__":
    print("Member 4 prediction module")
    print("Default model path:", DEFAULT_MODEL_PATH)
    print("Required feature order:", ", ".join(FEATURE_ORDER))
    print("Place Member 3's saved model at the path above before testing.")

# src/validation.py
from typing import Dict, Any, Tuple, Optional

# 6 user inputs matching CSV order (excluding debt ratio)
CASE_FIELDS = [
    ("age", "Applicant Age (positive whole number)", int),
    ("income", "Monthly Income (positive amount)", float),
    ("loan_amount", "Requested Loan Amount (positive amount)", float),
    ("credit_score", "Credit Score (whole number 300-850)", int),
    ("employment_years", "Employment Years (nonnegative whole number <= age)", int),
    ("num_dependants", "Number of Dependants (nonnegative whole number)", int),
]

# As referenced in the Challenge brief (Sample case where debt_ratio = 3000000 / (12 * 500000) = 0.5)
SAMPLE_RAW_CASE = {
    "age": "35",
    "income": "500000",
    "loan_amount": "3000000",
    "credit_score": "680",
    "employment_years": "5",
    "num_dependants": "2",
}

# 7-column order used for training & prediction (excludes default_amount & high_risk)
FEATURE_ORDER = [
    "age",
    "income",
    "loan_amount",
    "credit_score",
    "employment_years",
    "num_dependants",
    "debt_ratio",
]

def _parse_strict_int(val: Any, field_name: str) -> int:
    s = str(val).strip()
    if not s or "." in s:
        raise ValueError(f"{field_name} must be a whole number.")
    return int(s)

def validate_and_prepare_case(
    raw_inputs: Dict[str, Any]
) -> Tuple[bool, Optional[Dict[str, Any]], str]:
    try:
        # Positive whole age
        age = _parse_strict_int(raw_inputs["age"], "age")
        if age <= 0:
            return False, None, "Age must be a positive whole number."

        # Positive amounts (strip commas in case user types e.g.500,000)
        income = float(str(raw_inputs["income"]).replace(",", "").strip())
        loan_amount = float(str(raw_inputs["loan_amount"]).replace(",", "").strip())
        if income <= 0 or loan_amount <= 0:
            return False, None, "Income and loan_amount must be positive."

        # Whole credit score from 300 to 850
        credit_score = _parse_strict_int(raw_inputs["credit_score"], "credit_score")
        if not (300 <= credit_score <= 850):
            return False, None, "Credit score must be a whole number between 300 and 850."

        # Non-negative whole counts & employment_years <= age
        employment_years = _parse_strict_int(raw_inputs["employment_years"], "employment_years")
        num_dependants = _parse_strict_int(raw_inputs["num_dependants"], "num_dependants")
        if employment_years < 0 or num_dependants < 0:
            return False, None, "Employment years and num_dependants must be non-negative whole numbers."
        if employment_years > age:
            return False, None, "Employment years cannot exceed age."

        # Compute 7th feature: debt_ratio
        debt_ratio = round(loan_amount / (12.0 * income), 3)

        # Return dictionary in exact CSV feature order
        prepared = {
            "age": age,
            "income": income,
            "loan_amount": loan_amount,
            "credit_score": credit_score,
            "employment_years": employment_years,
            "num_dependants": num_dependants,
            "debt_ratio": debt_ratio,
        }
        return True, prepared, f"Case validated (debt_ratio = {debt_ratio})."

    except (KeyError, ValueError) as e:
        return False, None, f"Invalid or missing value: {e}"


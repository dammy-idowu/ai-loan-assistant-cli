"""Quick offline check of the saved classifier for the two fictional cases."""
from member4_prediction_tool import predict_case

CASES = [
    ("Challenge sample", {
        "age": 35, "income": 300000, "loan_amount": 1800000,
        "credit_score": 650, "employment_years": 7, "num_dependants": 2,
    }),
    ("Second fictional case", {
        "age": 29, "income": 180000, "loan_amount": 3240000,
        "credit_score": 590, "employment_years": 5, "num_dependants": 3,
    }),
]

if __name__ == "__main__":
    for name, case in CASES:
        result = predict_case(case)
        print(f"\n{name}")
        print("Inputs:", result["case_inputs"])
        print("Debt ratio:", result["debt_ratio"])
        print("Model tool:", result["tool"])
        print("Prediction:", result["prediction"], "-", result["class_meaning"])
        print(result["notice"])

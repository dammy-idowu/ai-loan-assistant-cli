# train_model.py
import os
import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report

from src.validation import FEATURE_ORDER

MODEL_PATH = "models/loan_risk_model.joblib"


def train_and_save_model(csv_path: str = "data/access_bank_loans.csv", model_path: str = MODEL_PATH) -> None:
    """Trains the loan risk classifier, prints evaluation metrics and saves the model as a .joblib file."""
    print("[Setup] Training loan risk model...")

    df = pd.read_csv(csv_path)                                                       # read data
    df["debt_ratio"] = (df["loan_amount"] / (12.0 * df["income"])).round(3)

    df = df[FEATURE_ORDER + ["high_risk"]].dropna()
    df = df[
        (df["age"] > 0)
        & (df["income"] > 0)
        & (df["loan_amount"] > 0)
        & (df["credit_score"].between(300, 850))
        & (df["employment_years"] >= 0)
        & (df["num_dependants"] >= 0)
        & (df["employment_years"] <= df["age"])
    ]

    X = df[FEATURE_ORDER]
    y = df["high_risk"].astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=42
    )

    pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", RandomForestClassifier(n_estimators=100, random_state=42)),
    ])
    pipeline.fit(X_train, y_train)

    y_pred_model = pipeline.predict(X_test)
    y_pred_zero = np.zeros_like(y_test)

    total_high_risk = int((y_test == 1).sum())
    missed_by_model = int(((y_test == 1) & (y_pred_model == 0)).sum())
    missed_by_zero = int(((y_test == 1) & (y_pred_zero == 0)).sum())

    print("=== HELD-OUT 20% STRATIFIED TEST SET (SEED=42) ===")
    print(f"Total actual high_risk=1 cases: {total_high_risk}")
    print(f"Always-Zero Baseline missed:    {missed_by_zero} of {total_high_risk} higher-risk cases")
    print(f"Trained Model missed:           {missed_by_model} of {total_high_risk} higher-risk cases")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred_model))

    os.makedirs(os.path.dirname(model_path), exist_ok=True)
    joblib.dump(pipeline, model_path)
    print(f"[Setup] Saved trained model to {model_path}\n")


if __name__ == "__main__":
    train_and_save_model()
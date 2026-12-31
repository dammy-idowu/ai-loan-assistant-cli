# Access Bank Loan Assistant — Member 4 integration pack

## Your assigned responsibility
Connect the saved classifier to the agent and verify predictions on two fictional cases.

## Important model handover
This pack contains a **backup classifier** trained from the supplied `access_bank_loans.csv` so integration work can proceed. It is not represented as Member 3's model. When Member 3 shares the reviewed `.joblib` model, replace `models/loan_risk_model.joblib` with that file and rerun the checks. Keep the team model's preprocessing and feature order exactly as trained.

## Feature order required by the challenge
1. `age`
2. `income`
3. `loan_amount`
4. `credit_score`
5. `employment_years`
6. `num_dependants`
7. `debt_ratio`

The target `high_risk` and `default_amount` must not be input features.

## Windows setup
Open PowerShell in this folder, activate your Python environment, then run:

```powershell
python -m pip install -r requirements.txt
```

Create a local `.env` by copying `.env.example`, then add your own Groq key:

```powershell
Copy-Item .env.example .env
notepad .env
```

Do not share or commit `.env`.

## If using the included backup model
Train it locally and generate its evaluation report:

```powershell
python train_backup_model.py
```

This preserves the source CSV and saves `models/loan_risk_model.joblib`.

## Verify the two cases through the actual agent tool

```powershell
python verify_member4_predictions.py
```

The script reports the actual `predict_current_case` tool call, the case values and debt ratio sent to the saved model, the direct model prediction, the tool result, and whether they agree.

## Two fictional cases

**Challenge sample:** age 35; income 300000; loan_amount 1800000; credit_score 650; employment_years 7; num_dependants 2. Formula debt ratio = `1800000 / (12 × 300000) = 0.500`.

**Second fictional case:** age 29; income 180000; loan_amount 3240000; credit_score 590; employment_years 5; num_dependants 3. Formula debt ratio = `3240000 / (12 × 180000) = 1.500`.

## Safety statement
This is an unofficial educational exercise using invented numbers. Class 1 means the model estimates higher risk; class 0 means it estimates lower risk. Neither is a probability or a lending decision, approval, rejection or eligibility determination. No personal identifiers should be requested.

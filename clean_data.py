"""Clean the loan data so it is ready for training the model.

What this script does:
    1. Reads access_bank_loans.csv. The original file is never changed.
    2. Checks every row for mistakes.
    3. Saves the good rows in access_bank_loans_clean.csv and the bad rows
       in access_bank_loans_removed_rows.csv.

How to run it:
    python clean_data.py
    python clean_data.py path/to/access_bank_loans.csv

Files it creates, next to the original:
    access_bank_loans_clean.csv         the good rows. Use this one for training.
    access_bank_loans_removed_rows.csv  the bad rows. Kept only as a record.

A row is bad if it has any of these:
    - a missing value
    - an age, income or loan amount that is zero or negative
    - a credit score below 300 or above 850
    - negative years of work or a negative number of dependants
    - a decimal in age, credit score, years of work or number of dependants
    - more years of work than age (for example, age 24 with 26 years of work)

With the supplied data, only the last one happens, and it removes 21 rows.
"""

import sys
from pathlib import Path

import pandas as pd

RAW_FILE = "access_bank_loans.csv"
CLEAN_FILE = "access_bank_loans_clean.csv"
REMOVED_FILE = "access_bank_loans_removed_rows.csv"

CASE_COLUMNS = [
    "age",
    "income",
    "loan_amount",
    "credit_score",
    "employment_years",
    "num_dependants",
]
REQUIRED_COLUMNS = CASE_COLUMNS + ["debt_ratio", "default_amount", "high_risk"]
WHOLE_NUMBER_COLUMNS = ["age", "credit_score", "employment_years", "num_dependants"]


def load_raw(path):
    path = Path(path)
    if not path.exists():
        sys.exit(
            f"Could not find {path}. Run this from the folder that holds {RAW_FILE}, "
            "or pass the file path."
        )

    df = pd.read_csv(path)

    missing_columns = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing_columns:
        sys.exit(f"{path} is missing these columns: {missing_columns}")
    return df


def find_problems(df):
    """Return a True/False column for each rule, True where a row breaks it."""
    problems = {
        "missing value": df[REQUIRED_COLUMNS].isnull().any(axis=1),
        "age not positive": df["age"] <= 0,
        "income not positive": df["income"] <= 0,
        "loan_amount not positive": df["loan_amount"] <= 0,
        "credit_score outside 300-850": (df["credit_score"] < 300)
        | (df["credit_score"] > 850),
        "negative count": (df["employment_years"] < 0) | (df["num_dependants"] < 0),
        "employment_years greater than age": df["employment_years"] > df["age"],
    }

    not_whole = pd.Series(False, index=df.index)
    for column in WHOLE_NUMBER_COLUMNS:
        not_whole = not_whole | (df[column] % 1 != 0)
    problems["not a whole number"] = not_whole

    return problems


def split_clean(df):
    problems = find_problems(df)
    invalid = pd.concat(problems.values(), axis=1).any(axis=1)
    return df[~invalid], df[invalid], problems


def ratio_mismatches(df):
    """Count rows where debt_ratio disagrees with loan / (12 x income)."""
    usable = df[df["income"] > 0]
    expected = (usable["loan_amount"] / (12 * usable["income"])).round(3)
    return int((expected != usable["debt_ratio"]).sum())


def main():
    raw_path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(RAW_FILE)
    df = load_raw(raw_path)

    clean, removed, problems = split_clean(df)

    folder = raw_path.parent
    clean.to_csv(folder / CLEAN_FILE, index=False)
    removed.to_csv(folder / REMOVED_FILE, index=False)

    print(f"Original rows: {len(df)}")
    print(f"Duplicate rows: {df.duplicated().sum()}")
    print(f"debt_ratio values that disagree with the formula: {ratio_mismatches(df)}")
    print()
    print("Rows breaking each rule:")
    for name, mask in problems.items():
        print(f"  {name:<36} {mask.sum()}")
    print()
    print(f"Removed rows: {len(removed)}")
    print(f"Clean rows:   {len(clean)}")
    print(
        "Class counts after cleaning:",
        clean["high_risk"].value_counts().sort_index().to_dict(),
    )
    print()
    print(f"Saved {folder / CLEAN_FILE}")
    print(f"Saved {folder / REMOVED_FILE}")


if __name__ == "__main__":
    main()

# src/predict_cli.py

import os
import joblib
import pandas as pd

DATA_PROCESSED = os.path.join("data", "processed_students.csv")
MODEL_PATH = os.path.join("models", "logreg_model.pkl")
SCALER_PATH = os.path.join("models", "scaler.pkl")


def ask_int(prompt: str, lo: int = 0, hi: int = 100) -> int:
    while True:
        try:
            v = int(input(prompt).strip())
            if lo <= v <= hi:
                return v
            print(f"❌ Enter a number between {lo} and {hi}.")
        except ValueError:
            print("❌ Please enter a valid integer.")


def ask_choice(prompt: str, choices: list[str]) -> str:
    # choices shown as 1..n
    while True:
        print(prompt)
        for i, c in enumerate(choices, 1):
            print(f"  {i}. {c}")
        s = input("Select option number: ").strip()
        if s.isdigit():
            idx = int(s)
            if 1 <= idx <= len(choices):
                return choices[idx - 1]
        print("❌ Invalid choice. Try again.\n")


def set_onehot(row: pd.DataFrame, col_name: str):
    # Only set if column exists in trained features
    if col_name in row.columns:
        row.at[0, col_name] = 1


def main():
    # --- Load model & scaler ---
    model = joblib.load(MODEL_PATH)
    scaler = joblib.load(SCALER_PATH)

    # --- Load feature columns from processed file (so columns always match) ---
    dfp = pd.read_csv(DATA_PROCESSED)

    # If your processed file contains target column, remove it from features
    feature_cols = [c for c in dfp.columns if c != "target"]

    # Create empty row with all features = 0
    row = pd.DataFrame([{c: 0 for c in feature_cols}])

    # --- Take inputs ---
    print("\n=== Student Pass/Fail Predictor ===\n")

    math = ask_int("Enter Math score (0-100): ")
    reading = ask_int("Enter Reading score (0-100): ")
    writing = ask_int("Enter Writing score (0-100): ")

    # Put scores
    for col, val in [("math score", math), ("reading score", reading), ("writing score", writing)]:
        if col in row.columns:
            row.at[0, col] = val

    gender = ask_choice("\nChoose Gender:", ["female", "male"])
    lunch = ask_choice("\nChoose Lunch:", ["standard", "free/reduced"])
    test_prep = ask_choice("\nTest Preparation Course:", ["none", "completed"])

    parent_edu = ask_choice(
        "\nParental level of education:",
        [
            "associate's degree",
            "bachelor's degree",
            "high school",
            "master's degree",
            "some college",
            "some high school",
        ],
    )

    race = ask_choice(
        "\nRace/Ethnicity group:",
        ["group A", "group B", "group C", "group D", "group E"],
    )

    # --- Set one-hot columns (only if those columns exist in your processed features) ---
    # gender
    set_onehot(row, f"gender_{gender}")

    # lunch
    set_onehot(row, f"lunch_{lunch}")

    # test preparation course (Kaggle column name usually: "test preparation course")
    # after get_dummies it becomes: "test preparation course_none" / "test preparation course_completed"
    set_onehot(row, f"test preparation course_{test_prep}")

    # parental education
    set_onehot(row, f"parental level of education_{parent_edu}")

    # race/ethnicity
    set_onehot(row, f"race/ethnicity_{race}")

    # --- Scale numeric columns (same scaler used in training) ---
    num_cols = [c for c in ["math score", "reading score", "writing score"] if c in row.columns]
    if num_cols:
        row.loc[:, num_cols] = scaler.transform(row[num_cols])

    # --- Predict ---
    pred = model.predict(row)[0]

    print("\n----------------------------")
    print("Prediction:", "Pass ✅" if int(pred) == 1 else "Fail ❌")
    print("----------------------------\n")


if __name__ == "__main__":
    main()

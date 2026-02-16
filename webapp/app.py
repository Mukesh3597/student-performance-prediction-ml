import os
import joblib
import pandas as pd
from flask import Flask, render_template, request, redirect, url_for

from db import init_db, insert_prediction, fetch_predictions

app = Flask(__name__)

DATA_PROCESSED = os.path.join("data", "processed_students.csv")
MODEL_PATH = os.path.join("models", "logreg_model.pkl")
SCALER_PATH = os.path.join("models", "scaler.pkl")

# Load model/scaler once
model = joblib.load(MODEL_PATH)
scaler = joblib.load(SCALER_PATH)

# Load feature columns so prediction row matches training
dfp = pd.read_csv(DATA_PROCESSED)
FEATURE_COLS = [c for c in dfp.columns if c != "target"]

def set_onehot(row_df: pd.DataFrame, col_name: str):
    if col_name in row_df.columns:
        row_df.at[0, col_name] = 1

def make_feature_row(payload: dict) -> pd.DataFrame:
    # All features 0
    row = pd.DataFrame([{c: 0 for c in FEATURE_COLS}])

    # scores
    for col in ["math score", "reading score", "writing score"]:
        if col in row.columns:
            row.at[0, col] = int(payload[col])

    # one-hot columns
    set_onehot(row, f"gender_{payload['gender']}")
    set_onehot(row, f"lunch_{payload['lunch']}")
    set_onehot(row, f"test preparation course_{payload['test_prep']}")
    set_onehot(row, f"parental level of education_{payload['parent_edu']}")
    set_onehot(row, f"race/ethnicity_{payload['race_group']}")

    # scale numeric cols
    num_cols = [c for c in ["math score", "reading score", "writing score"] if c in row.columns]
    if num_cols:
        row.loc[:, num_cols] = scaler.transform(row[num_cols])

    return row

@app.route("/", methods=["GET", "POST"])
def index():
    result_text = None

    if request.method == "POST":
        payload = {
            "math score": request.form["math_score"],
            "reading score": request.form["reading_score"],
            "writing score": request.form["writing_score"],
            "gender": request.form["gender"],                 # female/male
            "lunch": request.form["lunch"],                   # standard/free/reduced
            "test_prep": request.form["test_prep"],           # none/completed
            "parent_edu": request.form["parent_edu"],
            "race_group": request.form["race_group"],         # group A..E
        }

        row = make_feature_row(payload)
        pred = int(model.predict(row)[0])  # 1=Pass, 0=Fail
        result_text = "Pass ✅" if pred == 1 else "Fail ❌"

        # Save to DB (history)
        insert_prediction({
            "math_score": int(payload["math score"]),
            "reading_score": int(payload["reading score"]),
            "writing_score": int(payload["writing score"]),
            "gender": payload["gender"],
            "lunch": payload["lunch"],
            "test_prep": payload["test_prep"],
            "parent_edu": payload["parent_edu"],
            "race_group": payload["race_group"],
            "result": pred
        })

    return render_template("index.html", result=result_text)

@app.route("/history")
def history():
    rows = fetch_predictions(limit=50)
    return render_template("history.html", rows=rows)

if __name__ == "__main__":
    init_db()
    app.run(debug=True)

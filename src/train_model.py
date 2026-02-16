
# src/train_model.py

import os
import joblib
import pandas as pd

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, accuracy_score, classification_report


def main():
    # ---------- Paths (run from project root) ----------
    DATA_PATH = os.path.join("data", "processed_students.csv")
    MODEL_DIR = "models"
    os.makedirs(MODEL_DIR, exist_ok=True)

    MODEL_PATH = os.path.join(MODEL_DIR, "logreg_model.pkl")
    SCALER_PATH = os.path.join(MODEL_DIR, "scaler.pkl")

    # ---------- Load data ----------
    df = pd.read_csv("data/processed_students.csv")

    # Expecting a binary target column named "target"
    if "target" not in df.columns:
        raise ValueError("❌ 'target' column not found in processed_students.csv")

    X = df.drop("target", axis=1)
    y = df["target"]

    # ---------- Train/Test Split ----------
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # ---------- Scale only numeric score columns (if they exist) ----------
    num_cols = ["math score", "reading score", "writing score"]
    num_cols = [c for c in num_cols if c in X_train.columns]

    scaler = StandardScaler()
    if num_cols:
        X_train.loc[:, num_cols] = scaler.fit_transform(X_train[num_cols])
        X_test.loc[:, num_cols] = scaler.transform(X_test[num_cols])

    # ---------- Train Logistic Regression ----------
    lr = LogisticRegression(max_iter=1000)
    lr.fit(X_train, y_train)

    # ---------- Evaluate ----------
    y_pred = lr.predict(X_test)

    print("\n✅ Train Accuracy (%):", round(lr.score(X_train, y_train) * 100, 3))
    print("✅ Test  Accuracy (%):", round(accuracy_score(y_test, y_pred) * 100, 3))

    print("\n📌 Confusion Matrix:")
    print(confusion_matrix(y_test, y_pred))

    print("\n📌 Classification Report:")
    print(classification_report(y_test, y_pred))

    # ---------- Cross Validation on TRAIN set only ----------
    # (CV should use original y, not y_pred)
    cv_scores = cross_val_score(lr, X_train, y_train, cv=5)
    print("\n📌 CV Scores:", cv_scores)
    print("📌 CV Mean (%):", round(cv_scores.mean() * 100, 3))

    # ---------- Save model + scaler ----------
    joblib.dump(lr, MODEL_PATH)
    joblib.dump(scaler, SCALER_PATH)

    print(f"\n💾 Saved model  -> {MODEL_PATH}")
    print(f"💾 Saved scaler -> {SCALER_PATH}")


if __name__ == "__main__":
    main()

"""
STEP 4: ML-Based Diabetes Risk Prediction (closes the ML gap)
----------------------------------------------------------------
Trains a real RandomForestClassifier on the full PIMA Indian Diabetes
dataset (all 768 patients, both Outcome=0 and Outcome=1) to predict
diabetes risk from patient features. This is the actual ML component
referenced in the Literature Survey slide and project title -- until
now, everything else in the project (task allocation, treatment
simulation, optimization scoring) was rule-based, not learned.

HOW THIS PLUGS INTO THE EXISTING PIPELINE:
The trained model's predicted risk PROBABILITY (not just a 0/1 label)
is used to personalize the risk term in optimization_score() --
see the updated compute_personalized_risk() in simulation.py.
A patient the model considers high-risk gets their strategy risk
amplified; a lower-risk patient's strategy risk is left closer to
baseline. This makes "Risk" in the Benefit-Risk-Incompatibility
formula genuinely data-driven and personalized, not a fixed constant
per strategy.

Run this once to train + save the model:
    python3 step4_ml_risk_model.py
This produces risk_model.joblib, which simulation.py loads at runtime.
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report,
)
import joblib

RANDOM_STATE = 42

COLS = ["Pregnancies", "Glucose", "BloodPressure", "SkinThickness",
        "Insulin", "BMI", "DiabetesPedigreeFunction", "Age", "Outcome"]

FEATURES = ["Pregnancies", "Glucose", "BloodPressure", "SkinThickness",
            "Insulin", "BMI", "DiabetesPedigreeFunction", "Age"]


def load_and_clean(path="pima_diabetes.csv"):
    df = pd.read_csv(path, names=COLS)
    # 0 in these columns means "missing", not a real reading -- impute with median
    for c in ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]:
        median = df.loc[df[c] != 0, c].median()
        df[c] = df[c].replace(0, median)
    return df


def train_and_evaluate(df):
    X = df[FEATURES]
    y = df["Outcome"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
    )

    model = RandomForestClassifier(
        n_estimators=100, max_depth=6, random_state=RANDOM_STATE
    )
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    metrics = {
        "accuracy": round(accuracy_score(y_test, y_pred), 4),
        "precision": round(precision_score(y_test, y_pred), 4),
        "recall": round(recall_score(y_test, y_pred), 4),
        "f1_score": round(f1_score(y_test, y_pred), 4),
    }
    cm = confusion_matrix(y_test, y_pred)
    report = classification_report(y_test, y_pred)

    feature_importance = dict(zip(FEATURES, model.feature_importances_.round(4)))

    return model, metrics, cm, report, feature_importance, (X_train, X_test, y_train, y_test)


def main():
    df = load_and_clean()
    print(f"Loaded {len(df)} patients ({df['Outcome'].sum()} diabetic, "
          f"{len(df) - df['Outcome'].sum()} non-diabetic)\n")

    model, metrics, cm, report, feature_importance, splits = train_and_evaluate(df)

    print("=== Model Evaluation (held-out 20% test set, n={}) ===".format(len(splits[1])))
    for k, v in metrics.items():
        print(f"  {k}: {v}")

    print("\nConfusion Matrix:")
    print(f"                Predicted Neg  Predicted Pos")
    print(f"  Actual Neg    {cm[0][0]:<14}{cm[0][1]}")
    print(f"  Actual Pos    {cm[1][0]:<14}{cm[1][1]}")

    print("\nFull classification report:")
    print(report)

    print("Feature importance (what the model actually relies on):")
    for feat, imp in sorted(feature_importance.items(), key=lambda x: -x[1]):
        print(f"  {feat:<28}{imp}")

    joblib.dump(model, "risk_model.joblib")
    print("\nSaved trained model -> risk_model.joblib")

    return model, metrics


if __name__ == "__main__":
    main()

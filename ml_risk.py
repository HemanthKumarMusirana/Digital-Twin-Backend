"""
Loads the trained RandomForest risk model (from step4_ml_risk_model.py)
and exposes a single function: predict_risk_probability(patient).

This is the bridge between the ML model and the rest of the pipeline --
simulation.py imports this, not step4 directly, so the training script
and the runtime prediction path stay cleanly separated.
"""

import joblib
import pandas as pd
import os

_MODEL_PATH = os.path.join(os.path.dirname(__file__), "risk_model.joblib")
_model = None

FEATURES = ["Pregnancies", "Glucose", "BloodPressure", "SkinThickness",
            "Insulin", "BMI", "DiabetesPedigreeFunction", "Age"]


def _load_model():
    global _model
    if _model is None:
        if not os.path.exists(_MODEL_PATH):
            raise FileNotFoundError(
                "risk_model.joblib not found. Run step4_ml_risk_model.py first "
                "to train and save the model."
            )
        _model = joblib.load(_MODEL_PATH)
    return _model


def predict_risk_probability(patient: dict) -> float:
    """
    Returns the trained model's predicted probability (0-1) that this
    patient's profile is consistent with diabetes risk, based on the
    same 8 features (Pregnancies, Glucose, BloodPressure, SkinThickness,
    Insulin, BMI, DiabetesPedigreeFunction, Age) it was trained on.

    This is a REAL model output, not a placeholder -- it changes per
    patient based on their actual feature values.
    """
    model = _load_model()
    row = pd.DataFrame([{
        "Pregnancies": patient.get("pregnancies", 0),
        "Glucose": patient["glucose"],
        "BloodPressure": patient["bp_diastolic"],  # PIMA BloodPressure is DIASTOLIC
        "SkinThickness": patient.get("skin_thickness", 25),
        "Insulin": patient.get("insulin", 100),
        "BMI": patient["bmi"],
        "DiabetesPedigreeFunction": patient.get("diabetes_pedigree", 0.4),
        "Age": patient["age"],
    }])[FEATURES]

    # predict_proba returns [P(class=0), P(class=1)] -- we want P(high risk)
    proba = model.predict_proba(row)[0][1]
    return round(float(proba), 4)

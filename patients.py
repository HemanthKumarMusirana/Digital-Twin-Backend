"""
Patient data for the DigitalTwin-Precision dashboard demo.

These are the same 8 named patients already shown in the Lovable
frontend (Amara Okafor, Marcus Feldman, Priya Raman, etc.) so that
swapping from mock data to this backend is a drop-in replacement --
no frontend patient-list changes needed.

NOTE ON DATA SOURCE (be upfront about this in your report/viva):
The PIMA Indian Diabetes dataset used in step3_optimization_evaluation.py
has no patient names and no HbA1c column. For the DEMO dashboard, each
named patient below is a synthetic profile with realistic vitals
(glucose, HbA1c, BP, BMI) consistent with the PIMA dataset's value
ranges. The underlying simulation/optimization math (simulation.py)
is the same real logic validated in step3 against the actual PIMA
dataset -- only the patient identities here are illustrative, matching
your dashboard's existing demo patients.
"""

PATIENTS = {
    "DT-1042": {
        "id": "DT-1042",
        "name": "Amara Okafor",
        "age": 58,
        "status": "Alert",
        "glucose": 214.0,
        "hba1c": 9.1,
        "bp_systolic": 148.0,
        "bp_diastolic": 92.0,
        "bmi": 31.4,
        "insulin_sensitivity": "Low",
        # extra fields below are only used as ML model input (step4_ml_risk_model.py) --
        # not shown on the dashboard, but required since the model was trained on
        # the full PIMA feature set (Pregnancies, SkinThickness, Insulin, DPF)
        "pregnancies": 2, "skin_thickness": 34, "insulin": 145, "diabetes_pedigree": 0.62,
        "medications": [
            {"name": "Metformin", "dosage": "1000 mg twice daily", "since": "Mar 2021"},
            {"name": "Empagliflozin", "dosage": "10 mg daily", "since": "Jan 2024"},
            {"name": "Lisinopril", "dosage": "10 mg daily", "since": "Aug 2022"},
        ],
    },
    "DT-1078": {
        "id": "DT-1078",
        "name": "Marcus Feldman",
        "age": 64,
        "status": "Monitor",
        "glucose": 178.0,
        "hba1c": 7.9,
        "bp_systolic": 138.0,
        "bp_diastolic": 86.0,
        "bmi": 28.6,
        "insulin_sensitivity": "Moderate",
        "pregnancies": 0, "skin_thickness": 28, "insulin": 110, "diabetes_pedigree": 0.45,
        "medications": [
            {"name": "Metformin", "dosage": "850 mg twice daily", "since": "Feb 2019"},
            {"name": "Sitagliptin", "dosage": "100 mg daily", "since": "Jun 2023"},
        ],
    },
    "DT-1103": {
        "id": "DT-1103",
        "name": "Priya Raman",
        "age": 47,
        "status": "Stable",
        "glucose": 132.0,
        "hba1c": 6.6,
        "bp_systolic": 122.0,
        "bp_diastolic": 78.0,
        "bmi": 24.8,
        "insulin_sensitivity": "High",
        "pregnancies": 1, "skin_thickness": 22, "insulin": 85, "diabetes_pedigree": 0.31,
        "medications": [
            {"name": "Metformin", "dosage": "500 mg twice daily", "since": "Sep 2022"},
        ],
    },
    "DT-1119": {
        "id": "DT-1119",
        "name": "Elena Vasquez",
        "age": 71,
        "status": "Monitor",
        "glucose": 171.0,
        "hba1c": 8.2,
        "bp_systolic": 141.0,
        "bp_diastolic": 88.0,
        "bmi": 29.7,
        "insulin_sensitivity": "Low",
        "pregnancies": 3, "skin_thickness": 30, "insulin": 160, "diabetes_pedigree": 0.58,
        "medications": [
            {"name": "Metformin", "dosage": "1000 mg daily", "since": "Apr 2017"},
            {"name": "Glargine insulin", "dosage": "14 units at night", "since": "Nov 2023"},
        ],
    },
    "DT-1156": {
        "id": "DT-1156",
        "name": "Daniel Osei",
        "age": 39,
        "status": "Stable",
        "glucose": 128.0,
        "hba1c": 6.4,
        "bp_systolic": 118.0,
        "bp_diastolic": 76.0,
        "bmi": 23.9,
        "insulin_sensitivity": "High",
        "pregnancies": 0, "skin_thickness": 20, "insulin": 75, "diabetes_pedigree": 0.28,
        "medications": [
            {"name": "Metformin", "dosage": "500 mg daily", "since": "Jan 2024"},
        ],
    },
    "DT-1187": {
        "id": "DT-1187",
        "name": "Hanna Lindqvist",
        "age": 55,
        "status": "Alert",
        "glucose": 231.0,
        "hba1c": 9.6,
        "bp_systolic": 152.0,
        "bp_diastolic": 94.0,
        "bmi": 33.1,
        "insulin_sensitivity": "Low",
        "pregnancies": 4, "skin_thickness": 38, "insulin": 190, "diabetes_pedigree": 0.71,
        "medications": [
            {"name": "Metformin", "dosage": "1000 mg twice daily", "since": "Jul 2020"},
            {"name": "Glargine insulin", "dosage": "22 units at night", "since": "Mar 2024"},
            {"name": "Losartan", "dosage": "50 mg daily", "since": "Oct 2021"},
        ],
    },
    "DT-1204": {
        "id": "DT-1204",
        "name": "Tomas Bergstrom",
        "age": 62,
        "status": "Stable",
        "glucose": 141.0,
        "hba1c": 6.9,
        "bp_systolic": 128.0,
        "bp_diastolic": 80.0,
        "bmi": 26.3,
        "insulin_sensitivity": "Moderate",
        "pregnancies": 0, "skin_thickness": 25, "insulin": 100, "diabetes_pedigree": 0.38,
        "medications": [
            {"name": "Metformin", "dosage": "850 mg daily", "since": "May 2021"},
        ],
    },
    "DT-1231": {
        "id": "DT-1231",
        "name": "Yuki Tanaka",
        "age": 50,
        "status": "Monitor",
        "glucose": 157.0,
        "hba1c": 7.5,
        "bp_systolic": 135.0,
        "bp_diastolic": 85.0,
        "bmi": 27.2,
        "insulin_sensitivity": "Moderate",
        "pregnancies": 2, "skin_thickness": 27, "insulin": 120, "diabetes_pedigree": 0.42,
        "medications": [
            {"name": "Metformin", "dosage": "1000 mg daily", "since": "Dec 2022"},
        ],
    },
}

# In-memory store for doctor decisions (accept/modify), keyed by patient id.
# Resets when the server restarts -- fine for a demo; swap for a real DB later.
DOCTOR_DECISIONS = {}


def get_patient(patient_id: str):
    return PATIENTS.get(patient_id)


def list_patients():
    return list(PATIENTS.values())

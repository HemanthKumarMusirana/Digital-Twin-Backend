"""
DigitalTwin-Precision backend API.

Run locally:
    pip install -r requirements.txt
    uvicorn main:app --reload

Then open http://localhost:8000/docs to see and test every endpoint
interactively (FastAPI auto-generates this).

In Lovable, tell it: "connect this dashboard to my backend API at
http://localhost:8000" and point it at the endpoints below instead of
its own mock data.
"""

from datetime import datetime, timedelta
import random

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from patients import PATIENTS, DOCTOR_DECISIONS, get_patient, list_patients
from simulation import evaluate_patient, STRATEGY_LABELS

app = FastAPI(title="DigitalTwin-Precision API", version="1.0")

# Allow the Lovable-hosted frontend (and local dev) to call this API.
# Tighten this to your actual Lovable domain before a public demo.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------------------------------------------------------------------
# GET /api/patients  -- the sidebar patient list
# ---------------------------------------------------------------------
@app.get("/api/patients")
def api_list_patients():
    return [
        {
            "id": p["id"],
            "name": p["name"],
            "age": p["age"],
            "status": p["status"],
        }
        for p in list_patients()
    ]


# ---------------------------------------------------------------------
# GET /api/patients/{id}  -- the digital twin state card + medication history
# ---------------------------------------------------------------------
@app.get("/api/patients/{patient_id}")
def api_get_patient(patient_id: str):
    patient = get_patient(patient_id)
    if not patient:
        raise HTTPException(status_code=404, detail="Patient not found")

    return {
        "id": patient["id"],
        "name": patient["name"],
        "age": patient["age"],
        "status": patient["status"],
        "digital_twin": {
            "modeled_glucose": f'{patient["glucose"]:.0f} mg/dL',
            "modeled_hba1c": f'{patient["hba1c"]}%',
            "modeled_bp": f'{patient["bp_systolic"]:.0f}/{patient["bp_diastolic"]:.0f} mmHg',
            "modeled_bmi": patient["bmi"],
            "insulin_sensitivity": patient["insulin_sensitivity"],
        },
        "medication_history": patient["medications"],
    }


# ---------------------------------------------------------------------
# GET /api/patients/{id}/strategies  -- the Treatment Strategy Simulation cards
# ---------------------------------------------------------------------
@app.get("/api/patients/{patient_id}/strategies")
def api_get_strategies(patient_id: str):
    patient = get_patient(patient_id)
    if not patient:
        raise HTTPException(status_code=404, detail="Patient not found")

    result = evaluate_patient(patient)

    decision = DOCTOR_DECISIONS.get(patient_id)

    return {
        "patient_id": patient_id,
        "strategies": [
            {
                "strategy": s["strategy"],
                "label": s["label"],
                "predicted_glucose": f'{s["predicted_glucose"]:.0f} mg/dL',
                "predicted_hba1c": f'{s["predicted_hba1c"]}%',
                "predicted_bp": f'{s["predicted_bp"]} mmHg',
                "opt_score": s["display_score"],
                "risk_label": s["risk_label"],
                "recommended": s["recommended"],
            }
            for s in result["strategies"]
        ],
        "recommended_strategy": result["recommended_strategy"],
        "recommended_label": result["recommended_label"],
        "doctor_decision": decision,  # None until accept/modify is called
    }


# ---------------------------------------------------------------------
# GET /api/patients/{id}/strategies/{strategy}/explanation
# -- the "View Explanation" panel: Benefit/Risk/Incompatibility breakdown
# ---------------------------------------------------------------------
@app.get("/api/patients/{patient_id}/strategies/{strategy}/explanation")
def api_get_explanation(patient_id: str, strategy: str):
    patient = get_patient(patient_id)
    if not patient:
        raise HTTPException(status_code=404, detail="Patient not found")
    if strategy not in STRATEGY_LABELS:
        raise HTTPException(status_code=400, detail="Strategy must be A, B, or C")

    result = evaluate_patient(patient)
    match = next(s for s in result["strategies"] if s["strategy"] == strategy)

    return {
        "strategy": strategy,
        "label": match["label"],
        "opt_score": match["display_score"],
        "breakdown": {
            "benefit": match["benefit"],
            "risk": match["risk"],
            "incompatibility": match["incompatibility"],
        },
        "ml_risk_probability": match["ml_risk_probability"],
        "ml_note": "Risk is personalized using a RandomForest model's predicted risk probability, not a fixed constant.",
        "formula": "Score = Benefit − (Base Risk × (1 + ML Risk Probability)) − Incompatibility",
        "recommended": match["recommended"],
    }


# ---------------------------------------------------------------------
# POST /api/patients/{id}/accept  -- Accept Recommendation button
# ---------------------------------------------------------------------
@app.post("/api/patients/{patient_id}/accept")
def api_accept_recommendation(patient_id: str):
    patient = get_patient(patient_id)
    if not patient:
        raise HTTPException(status_code=404, detail="Patient not found")

    result = evaluate_patient(patient)
    strategy = result["recommended_strategy"]

    DOCTOR_DECISIONS[patient_id] = {
        "strategy": strategy,
        "label": result["recommended_label"],
        "action": "accepted",
        "timestamp": datetime.utcnow().isoformat(),
    }

    return {
        "message": f'Recommendation accepted for {patient["name"]} — logged for clinician record.',
        "strategy": strategy,
        "label": result["recommended_label"],
    }


# ---------------------------------------------------------------------
# POST /api/patients/{id}/modify  -- Modify button (doctor overrides)
# ---------------------------------------------------------------------
class ModifyRequest(BaseModel):
    strategy: str  # "A", "B", or "C"


@app.post("/api/patients/{patient_id}/modify")
def api_modify_strategy(patient_id: str, body: ModifyRequest):
    patient = get_patient(patient_id)
    if not patient:
        raise HTTPException(status_code=404, detail="Patient not found")
    if body.strategy not in STRATEGY_LABELS:
        raise HTTPException(status_code=400, detail="Strategy must be A, B, or C")

    DOCTOR_DECISIONS[patient_id] = {
        "strategy": body.strategy,
        "label": STRATEGY_LABELS[body.strategy],
        "action": "modified",
        "timestamp": datetime.utcnow().isoformat(),
    }

    return {
        "message": f'Modified to Strategy {body.strategy} for {patient["name"]}.',
        "strategy": body.strategy,
        "label": STRATEGY_LABELS[body.strategy],
    }


# ---------------------------------------------------------------------
# GET /api/patients/{id}/trend  -- 14-Day Trend chart
# ---------------------------------------------------------------------
@app.get("/api/patients/{patient_id}/trend")
def api_get_trend(patient_id: str):
    patient = get_patient(patient_id)
    if not patient:
        raise HTTPException(status_code=404, detail="Patient not found")

    # Deterministic per-patient "history" -- seeded so it's stable across
    # calls instead of jumping around every refresh.
    rng = random.Random(patient_id)
    today = datetime.utcnow().date()
    points = []
    glucose = patient["glucose"]
    hba1c = patient["hba1c"]
    for i in range(13, -1, -1):
        day = today - timedelta(days=i)
        glucose_wobble = glucose + rng.uniform(-12, 12)
        hba1c_wobble = hba1c + rng.uniform(-0.15, 0.15)
        points.append(
            {
                "date": day.isoformat(),
                "label": f"D-{i}" if i > 0 else "Today",
                "glucose": round(glucose_wobble, 1),
                "hba1c": round(hba1c_wobble, 2),
            }
        )

    return {"patient_id": patient_id, "trend": points}


@app.get("/")
def root():
    return {
        "status": "ok",
        "message": "DigitalTwin-Precision API is running. See /docs for endpoints.",
    }

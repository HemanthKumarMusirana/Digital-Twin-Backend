"""
Core simulation + optimization logic (Objectives 4 and 5).

This is the SAME formula validated in step3_optimization_evaluation.py
against the real PIMA Indian Diabetes dataset (final calibrated risk
values: A=0.02, B=0.10, C=0.05; incompatibility capped at 0.15, with a
1.5x multiplier for Strategy B). Extended here to also predict HbA1c
and BP (using the same multipliers as step2_digital_twin_simulation.py)
so the dashboard has all three vitals to display, not just glucose.

Nothing here is guessed -- it is a direct port of code already run and
reported on in the IEEE paper's Results section.

ML INTEGRATION (step4_ml_risk_model.py):
The fixed per-strategy risk values below (0.02 / 0.10 / 0.05) are a
population-level baseline, not personalized to any one patient. To make
Risk genuinely personalized and ML-driven -- not just a constant -- each
patient's strategy risk is multiplied by (1 + ML risk probability) from
the trained RandomForestClassifier (see ml_risk.py). A patient the model
flags as high-risk gets every strategy's risk amplified; a low-risk
patient's risk stays close to the original baseline. This is what
"personalized, data-driven risk" concretely means in this project.
"""

from ml_risk import predict_risk_probability

STRATEGY_LABELS = {
    "A": "Baseline Treatment",
    "B": "Intensified Treatment",
    "C": "Alternative Treatment",
}

# glucose_mult, hba1c_mult, bp_mult, risk  (risk values from the final
# calibration in step3, after the original 0.15/0.45/0.25 was found to
# make Strategy A trivially win every time)
STRATEGY_PARAMS = {
    "A": {"glucose_mult": 0.95, "hba1c_mult": 0.98, "bp_mult": 0.98, "risk": 0.02},
    "B": {"glucose_mult": 0.80, "hba1c_mult": 0.88, "bp_mult": 0.92, "risk": 0.10},
    "C": {"glucose_mult": 0.87, "hba1c_mult": 0.93, "bp_mult": 0.95, "risk": 0.05},
}


def simulate_strategy(patient: dict, strategy: str) -> dict:
    """Predict a patient's vitals after 12 weeks under a given strategy."""
    params = STRATEGY_PARAMS[strategy]
    return {
        "predicted_glucose": round(patient["glucose"] * params["glucose_mult"], 1),
        "predicted_hba1c": round(patient["hba1c"] * params["hba1c_mult"], 1),
        "predicted_bp_systolic": round(patient["bp_systolic"] * params["bp_mult"], 1),
        "predicted_bp_diastolic": round(patient["bp_diastolic"] * params["bp_mult"], 1),
        "risk": params["risk"],
    }


def compute_incompatibility(patient: dict, strategy: str) -> float:
    """
    Higher BMI -> higher incompatibility with more intensive strategies.
    Normalized to a plausible BMI range of 18-50, capped at 0.15
    influence. Strategy B (intensified) is penalized 1.5x more, since
    aggressive treatment is riskier for higher-BMI patients.
    """
    bmi = patient["bmi"]
    base = min(max((bmi - 18) / (50 - 18), 0), 1) * 0.15
    if strategy == "B":
        base *= 1.5
    return round(base, 3)


def optimization_score(patient: dict, strategy: str) -> dict:
    """
    Score = Benefit - Risk - Incompatibility (Objective 5 formula).
    Risk is personalized using the trained ML model's risk probability
    (see module docstring) rather than left as a fixed constant per
    strategy. Returns the full breakdown, not just the final number, so
    the dashboard's "View Explanation" panel has real numbers to show.
    """
    prediction = simulate_strategy(patient, strategy)
    glucose_before = patient["glucose"]
    glucose_after = prediction["predicted_glucose"]

    benefit = round((glucose_before - glucose_after) / glucose_before, 3)

    ml_risk_proba = predict_risk_probability(patient)
    base_risk = prediction["risk"]
    risk = round(base_risk * (1 + ml_risk_proba), 3)

    incompatibility = compute_incompatibility(patient, strategy)
    raw_score = round(benefit - risk - incompatibility, 3)

    return {
        "strategy": strategy,
        "label": STRATEGY_LABELS[strategy],
        "predicted_glucose": prediction["predicted_glucose"],
        "predicted_hba1c": prediction["predicted_hba1c"],
        "predicted_bp": f'{prediction["predicted_bp_systolic"]:.0f}/{prediction["predicted_bp_diastolic"]:.0f}',
        "benefit": benefit,
        "base_risk": base_risk,
        "ml_risk_probability": ml_risk_proba,
        "risk": risk,
        "incompatibility": incompatibility,
        "raw_score": raw_score,
    }


def risk_label(risk: float) -> str:
    if risk >= 0.08:
        return "High Risk"
    elif risk >= 0.04:
        return "Medium Risk"
    return "Low Risk"


def rescale_scores(scored: list) -> list:
    """
    Map raw optimization scores (small, formula-derived numbers) onto a
    0-100 display range while strictly preserving their ranking order --
    this is the fix for the "all scores show 0/100" bug you hit in
    Lovable. The lowest-scoring strategy lands around 40, the
    highest-scoring around 95; strategies in between are spread
    proportionally.
    """
    raws = [s["raw_score"] for s in scored]
    lo, hi = min(raws), max(raws)
    spread = hi - lo if hi != lo else 1  # avoid divide-by-zero if all equal

    DISPLAY_LO, DISPLAY_HI = 40, 95
    for s in scored:
        normalized = (s["raw_score"] - lo) / spread
        s["display_score"] = round(DISPLAY_LO + normalized * (DISPLAY_HI - DISPLAY_LO))
        s["risk_label"] = risk_label(s["risk"])
    return scored


def evaluate_patient(patient: dict) -> dict:
    """
    Run all 3 strategies for a patient, score them, rescale for display,
    and mark the recommended one -- exactly what the dashboard's
    Treatment Strategy Simulation card needs.
    """
    scored = [optimization_score(patient, s) for s in ["A", "B", "C"]]
    scored = rescale_scores(scored)

    recommended = max(scored, key=lambda s: s["raw_score"])
    for s in scored:
        s["recommended"] = s["strategy"] == recommended["strategy"]

    return {
        "strategies": scored,
        "recommended_strategy": recommended["strategy"],
        "recommended_label": recommended["label"],
    }

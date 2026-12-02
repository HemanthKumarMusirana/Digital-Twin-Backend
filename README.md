# DigitalTwin-Precision Backend API

FastAPI backend that serves real, computed treatment simulation and
optimization results to the Lovable dashboard — replacing its current
mock/hardcoded data.

The math here is not new: `simulation.py` is a direct port of the
formulas already validated in `step2_digital_twin_simulation.py` and
`step3_optimization_evaluation.py` (same risk calibration: A=0.02,
B=0.10, C=0.05; same incompatibility formula), extended to also predict
HbA1c and BP so the dashboard has every field it needs.

**NEW — the ML component (`step4_ml_risk_model.py` + `ml_risk.py`):**
A RandomForestClassifier is trained on the full PIMA Indian Diabetes
dataset (768 patients, both diabetic and non-diabetic) to predict
diabetes risk from 8 clinical features. Real, honestly-reported metrics
on a held-out 20% test set:

| Metric | Value |
|---|---|
| Accuracy | 74.0% |
| Precision | 66.7% |
| Recall | 51.9% |
| F1 Score | 58.3% |

Top features by importance: Glucose (33.7%), BMI (17.3%), Age (11.4%) —
consistent with medical literature, worth mentioning in your viva if asked.

The model's predicted risk **probability** (not just a 0/1 label) is
used to personalize the Risk term in the optimization formula:
`risk = base_strategy_risk × (1 + ML_risk_probability)`. This means two
patients on the identical strategy get genuinely different risk
penalties based on their real feature profile — verified in testing:
a higher-severity patient showed ML risk probability 0.75 vs. 0.26 for
a stable patient, changing their respective recommended strategies.

To retrain the model yourself (not required — `risk_model.joblib` is
already included and ready to use):
```bash
python3 step4_ml_risk_model.py
```

## 1. Run it locally

```bash
cd digitaltwin-backend
pip install -r requirements.txt
uvicorn main:app --reload
```

Server runs at `http://localhost:8000`. Open `http://localhost:8000/docs`
in a browser to see and test every endpoint interactively (FastAPI
builds this automatically — genuinely useful for your viva if a panel
asks "show me the backend").

## 2. Endpoints

| Method | Path | What it returns |
|---|---|---|
| GET | `/api/patients` | Patient list (id, name, age, status) — for the sidebar |
| GET | `/api/patients/{id}` | Digital twin state + medication history |
| GET | `/api/patients/{id}/strategies` | All 3 strategies scored, rescaled to 0-100, with recommendation flag |
| GET | `/api/patients/{id}/strategies/{A\|B\|C}/explanation` | Benefit/Risk/Incompatibility breakdown — for "View Explanation" |
| POST | `/api/patients/{id}/accept` | Logs doctor acceptance of the recommended strategy |
| POST | `/api/patients/{id}/modify` | Logs doctor override — body: `{"strategy": "A"}` |
| GET | `/api/patients/{id}/trend` | 14-day glucose/HbA1c trend data |

Patient IDs: `DT-1042`, `DT-1078`, `DT-1103`, `DT-1119`, `DT-1156`,
`DT-1187`, `DT-1204`, `DT-1231` — same IDs already shown in your
Lovable dashboard, so nothing on the frontend needs renaming.

## 3. Connect Lovable to this backend

In your Lovable chat, say:

> "Connect this dashboard to my backend API at http://localhost:8000.
> Replace the mock patient list with a fetch to GET /api/patients.
> Replace the mock strategy cards with a fetch to
> GET /api/patients/{id}/strategies — use the `opt_score` field
> directly for the score display (it's already scaled 0-100, don't
> rescale it again). Use `recommended: true/false` on each strategy to
> show the Recommended badge. For 'View Explanation', fetch
> GET /api/patients/{id}/strategies/{strategy}/explanation and show
> the `breakdown` object (benefit, risk, incompatibility), plus the
> `ml_risk_probability` field as a fourth line ("ML-predicted risk:
> XX%") so the explanation panel shows the model's contribution
> explicitly. For 'Accept
> Recommendation', POST to /api/patients/{id}/accept. For 'Modify',
> POST to /api/patients/{id}/modify with the chosen strategy in the
> body, then show the returned message as a toast."

Lovable understands "connect to my backend API at [URL]" natively —
it will rewrite its own fetch calls.

## 4. For your final demo

Two options:
- Run this locally (`uvicorn main:app --reload`) alongside the Lovable
  preview during your review — simplest, zero setup cost.
- Deploy it for free on Render or Railway so it's always live and
  reachable, useful if your panel wants to poke at it themselves or
  if you're presenting from a different machine than the one you built
  it on.

## 5. Known limitations (mention these in your report, don't hide them)

- Patient identities (names, ages) are synthetic/illustrative — the
  PIMA Indian Diabetes dataset used for the actual paper evaluation has
  no names and no HbA1c column. The optimization *math* is the same
  real formula validated against PIMA; only these 8 demo patients'
  identities are for dashboard illustration.
- Doctor decisions (`DOCTOR_DECISIONS`) are stored in memory and reset
  when the server restarts. Fine for a demo; would need a real database
  for production use.
- The ML model's input features (Pregnancies, SkinThickness, Insulin,
  DiabetesPedigreeFunction) aren't shown on the dashboard for the 8 demo
  patients — they're synthetic values assigned in `patients.py` purely so
  the model has a full feature vector to score, since these named demo
  patients don't correspond to actual PIMA dataset rows. The model
  itself was trained on 768 REAL PIMA patients — only the demo patients'
  extra input fields are illustrative. Worth stating exactly this way if
  asked in your viva.
- The PIMA dataset's "Pregnancies" feature applies to all demo patients
  regardless of gender (set to 0 for male-presenting names) since the
  model requires a value for every trained feature — a known quirk of
  reusing this dataset's feature set for a mixed-gender demo population.
- The 14-day trend is generated with a per-patient seeded random walk
  around each patient's current vitals, not a real historical log
  (no such log exists in this project's scope).

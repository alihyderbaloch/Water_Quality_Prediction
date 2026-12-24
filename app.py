from pathlib import Path
import pandas as pd
import joblib
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

BASE = Path(__file__).resolve().parent
MODELS = BASE / "models"
DATASET = BASE / "dataset" / "water_potability.csv"

app = FastAPI(
    title="Water Potability Prediction API",
    description="Educational machine-learning comparison for water potability.",
    version="1.0.0"
)

FEATURES = [
    "ph", "Hardness", "Solids", "Chloramines", "Sulfate",
    "Conductivity", "Organic_carbon", "Trihalomethanes", "Turbidity"
]

class WaterSample(BaseModel):
    ph: float = Field(..., description="pH value")
    Hardness: float
    Solids: float
    Chloramines: float
    Sulfate: float
    Conductivity: float
    Organic_carbon: float
    Trihalomethanes: float
    Turbidity: float

def load_model(filename):
    path = MODELS / filename
    if not path.exists():
        return None
    return joblib.load(path)

baseline_dt = load_model("decision_tree.joblib")
baseline_rf = load_model("random_forest.joblib")
paper1_artifact = load_model("paper1_decision_tree.joblib")
paper2_rf = load_model("paper2_random_forest.joblib")

# Paper 1 used discretization on the complete source dataset.
# Recreate the same bin edges from that dataset for inference.
paper1_bins = {}
if DATASET.exists():
    source = pd.read_csv(DATASET)
    for col in ["ph", "Sulfate", "Trihalomethanes"]:
        _, edges = pd.cut(source[col], bins=10, retbins=True, duplicates="drop")
        paper1_bins[col] = edges

@app.get("/")
def home():
    return {
        "message": "Water Potability Prediction API is running.",
        "docs": "/docs",
        "models_loaded": {
            "baseline_decision_tree": baseline_dt is not None,
            "baseline_random_forest": baseline_rf is not None,
            "paper1_decision_tree": paper1_artifact is not None,
            "paper2_random_forest": paper2_rf is not None
        }
    }

@app.get("/health")
def health():
    return {"status": "ok"}

def label(prediction):
    return "Potable (1)" if int(prediction) == 1 else "Not Potable (0)"

@app.post("/predict")
def predict(sample: WaterSample):
    values = sample.model_dump()
    raw = pd.DataFrame([values], columns=FEATURES)
    results = {}

    if baseline_dt is not None:
        pred = baseline_dt.predict(raw)[0]
        results["baseline_decision_tree"] = {
            "prediction": int(pred), "label": label(pred)
        }

    if baseline_rf is not None:
        pred = baseline_rf.predict(raw)[0]
        results["baseline_random_forest"] = {
            "prediction": int(pred), "label": label(pred)
        }

    if paper2_rf is not None:
        pred = paper2_rf.predict(raw)[0]
        results["paper2_random_forest"] = {
            "prediction": int(pred), "label": label(pred)
        }

    if paper1_artifact is not None:
        if not paper1_bins:
            raise HTTPException(status_code=500, detail="Dataset needed for Paper 1 bin edges is missing.")
        paper1_frame = raw.copy()
        for col, edges in paper1_bins.items():
            values_col = paper1_frame[col]
            binned = pd.cut(values_col, bins=edges, include_lowest=True).astype("object")
            binned[values_col.isna()] = "unknown"
            paper1_frame[col] = binned.astype(str)

        columns = paper1_artifact["columns"]
        encoded = pd.get_dummies(paper1_frame).reindex(columns=columns, fill_value=0)
        pred = paper1_artifact["model"].predict(encoded)[0]
        results["paper1_decision_tree"] = {
            "prediction": int(pred), "label": label(pred),
            "note": "Paper-inspired approximation"
        }

    if not results:
        raise HTTPException(status_code=503, detail="No model files were loaded.")

    return {
        "warning": "Educational prediction only. This is not a certified drinking-water safety test.",
        "predictions": results
    }

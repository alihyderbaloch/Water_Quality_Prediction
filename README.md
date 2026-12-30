# AquaSense AI — Water Quality Intelligence Platform

An educational machine-learning project for exploring water potability classification. The frontend combines a live Hugging Face Gradio prediction interface, a lightweight Three.js visualization, model evaluation results, dataset information, and Random Forest feature-importance insights.

> **Safety note:** This project is for learning and research. A model prediction is not a certified drinking-water safety result. Use accredited laboratory testing to determine whether water is safe to drink.

## What is included

- **Prediction Lab:** accepts nine water-quality measurements and requests predictions from the deployed Hugging Face Space.
- **3D visualization:** a lightweight animated water core and four model nodes, built with Three.js.
- **Model comparison:** displays the saved evaluation metrics for the two baseline models and two paper-inspired experiments.
- **Dataset profile:** summarizes the 3,276-row water potability dataset, class distribution, and missing values.
- **Feature importance:** shows impurity-based feature importance from the trained baseline Random Forest model. This is not a causal explanation for an individual prediction.

## Models and reported results

| Experiment | Accuracy | Precision | Recall | F1-score | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Decision Tree (baseline) | 59.15% | 47.62% | 46.88% | 47.24% | — |
| Random Forest (baseline) | 66.67% | 67.50% | 28.13% | 39.71% | — |
| Paper 1 — Decision Tree (approximation) | 54.12% | 41.70% | 44.14% | 42.88% | 52.32% |
| Paper 2 — Random Forest (approximation) | 57.67% | 58.82% | 49.38% | 53.69% | 62.59% |

The baseline and paper-inspired experiments use different evaluation procedures, so these rows should not be interpreted as a perfectly controlled head-to-head benchmark. The paper experiments are approximations where the original papers did not provide enough implementation detail for exact reproduction. The baseline Random Forest's higher accuracy should also be read alongside its lower potable-class recall.

## Run the frontend

Requirements: Node.js and npm.

```powershell
cd frontend
npm install
npm run dev
```

Open the local URL printed by Vite (usually `http://localhost:5173`). To create a production build:

```powershell
npm run build
```

The Prediction Lab currently connects to the Hugging Face Space `alihyder7/water-quality-prediction` and calls its `/predict_water` Gradio endpoint. Keep this endpoint and its input names in sync with the deployed Space if that service changes.

## Local FastAPI backend

The repository also contains `app.py`, a FastAPI backend with `/`, `/health`, and `/predict` routes. Install the Python dependencies from the project root, then run:

```powershell
pip install -r requirements.txt
uvicorn app:app --reload --host 127.0.0.1 --port 7860
```

The frontend's current live prediction flow uses the Hugging Face Gradio Space rather than this local FastAPI server.

## Project structure

```text
Water_Quality_Prediction/
├── app.py                         # FastAPI inference API
├── main.py                        # Baseline model training and evaluation
├── paper_experiments.py            # Paper-inspired experiments
├── dataset/
│   └── water_potability.csv
├── models/                        # Saved model artifacts and metric CSV files
└── frontend/
    ├── index.html
    ├── package.json
    └── src/
        ├── main.js                 # Three.js scene + Gradio prediction flow
        └── style.css
```

## Technology

- Python, pandas, scikit-learn, joblib, FastAPI
- JavaScript (Vite), Three.js, `@gradio/client`
- Hugging Face Spaces for the deployed Gradio prediction service

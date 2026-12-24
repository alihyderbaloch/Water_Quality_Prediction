"""
Research-paper experiments for Water Potability Prediction.
Run from the project folder:
    python paper_experiments.py

Important:
- This file is separate from main.py. Keep main.py as your baseline.
- Paper 1 says to discretize pH, Sulfate and Trihalomethanes and replace
  missing values with "unknown". Its figure does not provide readable
  numeric cut-off values, so this script uses 10 equal-width bins as an
  approximation. Do NOT call this an exact reproduction.
- Paper 2 removes incomplete rows, balances classes by undersampling
  potable samples to 811, and uses 70/20/10 train/validation/test.
  Its exact RF hyperparameters and random seed are not fully reported.
"""

from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "dataset" / "water_potability.csv"
OUT = ROOT / "models"
OUT.mkdir(exist_ok=True)

df = pd.read_csv(DATA_PATH)
target = "Potability"
features = [c for c in df.columns if c != target]

def show_scores(name, model, X_test, y_test):
    start = perf_counter()
    pred = model.predict(X_test)
    elapsed = perf_counter() - start
    result = {
        "Experiment": name,
        "Accuracy": accuracy_score(y_test, pred),
        "Precision": precision_score(y_test, pred, zero_division=0),
        "Recall": recall_score(y_test, pred, zero_division=0),
        "F1": f1_score(y_test, pred, zero_division=0),
        "ROC_AUC": np.nan,
        "Inference_seconds": elapsed,
    }
    if hasattr(model, "predict_proba"):
        try:
            result["ROC_AUC"] = roc_auc_score(y_test, model.predict_proba(X_test)[:, 1])
        except ValueError:
            pass
    print(f"\n{name}")
    for k, v in result.items():
        if k != "Experiment":
            print(f"{k}: {v:.4f}" if pd.notna(v) else f"{k}: N/A")
    return result

results = []

# ---------------------------------------------------------
# PAPER 1 APPROXIMATION: Decision Tree + categorical bins
# ---------------------------------------------------------
p1 = df.copy()
for col in ["ph", "Sulfate", "Trihalomethanes"]:
    # Paper describes discretization and an "unknown" category.
    # Numeric cut-off values were not clearly recoverable from the figure.
    binned = pd.cut(p1[col], bins=10, duplicates="drop").astype("object")
    binned[p1[col].isna()] = "unknown"
    p1[col] = binned.astype(str)

X1 = p1[features]
y1 = p1[target]
X1_train, X1_test, y1_train, y1_test = train_test_split(
    X1, y1, test_size=0.20, random_state=42, stratify=y1
)
# One-hot encoding allows scikit-learn DecisionTree to use categories.
X1_train = pd.get_dummies(X1_train)
X1_test = pd.get_dummies(X1_test)
X1_train, X1_test = X1_train.align(X1_test, join="left", axis=1, fill_value=0)

p1_model = DecisionTreeClassifier(random_state=42)
p1_model.fit(X1_train, y1_train)
results.append(show_scores("Paper 1 - Decision Tree (approximate bins)", p1_model, X1_test, y1_test))
joblib.dump({"model": p1_model, "columns": X1_train.columns.tolist()}, OUT / "paper1_decision_tree.joblib")

# ---------------------------------------------------------
# PAPER 2 APPROXIMATION: clean rows + undersample + RF
# ---------------------------------------------------------
p2 = df.dropna().drop_duplicates().copy()
class0 = p2[p2[target] == 0]
class1 = p2[p2[target] == 1]

# The paper reports 811 non-potable and 1200 potable records before
# balancing. It undersamples the majority class to 811.
if len(class0) == 811 and len(class1) >= 811:
    majority = class1.sample(n=811, random_state=42)
    balanced = pd.concat([class0, majority]).sample(frac=1, random_state=42)
elif len(class1) == 811 and len(class0) >= 811:
    majority = class0.sample(n=811, random_state=42)
    balanced = pd.concat([majority, class1]).sample(frac=1, random_state=42)
else:
    # Dataset cleaning may produce slightly different counts due to version.
    # Balance to the smaller class, and print the actual counts.
    n = min(len(class0), len(class1))
    balanced = pd.concat([
        class0.sample(n=n, random_state=42),
        class1.sample(n=n, random_state=42)
    ]).sample(frac=1, random_state=42)

print("\nPAPER 2 DATA AFTER CLEANING/BALANCING")
print("Rows:", len(balanced))
print(balanced[target].value_counts().sort_index().to_dict())

X2 = balanced[features]
y2 = balanced[target]

# Paper split: 70% train, 20% validation, 10% test.
X2_train, X2_temp, y2_train, y2_temp = train_test_split(
    X2, y2, test_size=0.30, random_state=42, stratify=y2
)
X2_val, X2_test, y2_val, y2_test = train_test_split(
    X2_temp, y2_temp, test_size=1/3, random_state=42, stratify=y2_temp
)

# The paper does not disclose all RF hyperparameters. 100 trees is a
# documented, reproducible baseline choice, not a verified exact match.
p2_model = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("classifier", RandomForestClassifier(
        n_estimators=100, random_state=42, n_jobs=-1
    ))
])
p2_model.fit(X2_train, y2_train)
print("\nPaper 2 validation accuracy:",
      f"{accuracy_score(y2_val, p2_model.predict(X2_val)):.4f}")
results.append(show_scores("Paper 2 - Random Forest (approximate settings)", p2_model, X2_test, y2_test))
joblib.dump(p2_model, OUT / "paper2_random_forest.joblib")

comparison = pd.DataFrame(results)
comparison.to_csv(OUT / "paper_experiment_comparison.csv", index=False)
print("\nSaved models in:", OUT)
print("Saved comparison:", OUT / "paper_experiment_comparison.csv")
print("\nReminder: these are paper-inspired approximations, not exact reproductions.")

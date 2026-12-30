
"""
AquaSense AI - Advanced ML Experiments

Experiments:
1. Decision Tree
2. Random Forest
3. Random Forest + IQR Clipping
4. Random Forest + KNN Imputation
5. XGBoost

Uses a stratified 70/15/15 train-validation-test split.
Keeps original baseline model files untouched.
"""

import os
import time
import warnings

import joblib
import numpy as np
import pandas as pd

from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer, KNNImputer
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    classification_report,
    confusion_matrix,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from xgboost import XGBClassifier

warnings.filterwarnings("ignore")

# --------------------------------------------------
# 1. SETTINGS
# --------------------------------------------------

RANDOM_STATE = 42

DATA_PATH = os.path.join("dataset", "water_potability.csv")
OUTPUT_DIR = os.path.join("models", "advanced")

os.makedirs(OUTPUT_DIR, exist_ok=True)

# --------------------------------------------------
# 2. LOAD DATASET
# --------------------------------------------------

print("\n" + "=" * 65)
print("AquaSense AI - Advanced Experiments")
print("=" * 65)

df = pd.read_csv(DATA_PATH)

X = df.drop("Potability", axis=1)
y = df["Potability"]

print("\nDataset loaded successfully.")
print("Dataset shape:", df.shape)
print("Features:", X.shape[1])
print("Target distribution:")
print(y.value_counts())

# --------------------------------------------------
# 3. TRAIN / VALIDATION / TEST SPLIT
# --------------------------------------------------

X_train, X_temp, y_train, y_temp = train_test_split(
    X,
    y,
    test_size=0.30,
    random_state=RANDOM_STATE,
    stratify=y,
)

X_val, X_test, y_val, y_test = train_test_split(
    X_temp,
    y_temp,
    test_size=0.50,
    random_state=RANDOM_STATE,
    stratify=y_temp,
)

print("\nData split:")
print("Training:", X_train.shape)
print("Validation:", X_val.shape)
print("Testing:", X_test.shape)

# --------------------------------------------------
# 4. CUSTOM IQR CLIPPING
# --------------------------------------------------

class IQRClipper(BaseEstimator, TransformerMixin):

    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float)

        q1 = np.nanpercentile(X, 25, axis=0)
        q3 = np.nanpercentile(X, 75, axis=0)

        iqr = q3 - q1

        self.lower_ = q1 - 1.5 * iqr
        self.upper_ = q3 + 1.5 * iqr

        return self

    def transform(self, X):
        X = np.asarray(X, dtype=float)

        return np.clip(
            X,
            self.lower_,
            self.upper_,
        )

# --------------------------------------------------
# 5. DEFINE EXPERIMENTS
# --------------------------------------------------

experiments = {

    "Decision Tree": Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("model", DecisionTreeClassifier(
            random_state=RANDOM_STATE
        )),
    ]),

    "Random Forest": Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("model", RandomForestClassifier(
            n_estimators=100,
            random_state=RANDOM_STATE,
            n_jobs=2,
            class_weight="balanced",
        )),
    ]),

    "Random Forest + IQR Clipping": Pipeline([
        ("outlier_clipping", IQRClipper()),
        ("imputer", SimpleImputer(strategy="median")),
        ("model", RandomForestClassifier(
            n_estimators=100,
            random_state=RANDOM_STATE,
            n_jobs=2,
            class_weight="balanced",
        )),
    ]),

    "Random Forest + KNN Imputation": Pipeline([
        ("scaler", StandardScaler()),
        ("imputer", KNNImputer(n_neighbors=5)),
        ("model", RandomForestClassifier(
            n_estimators=100,
            random_state=RANDOM_STATE,
            n_jobs=2,
            class_weight="balanced",
        )),
    ]),

    "XGBoost": Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("model", XGBClassifier(
            n_estimators=100,
            max_depth=4,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=RANDOM_STATE,
            eval_metric="logloss",
            n_jobs=2,
        )),
    ]),
}

# --------------------------------------------------
# 6. VALIDATION EXPERIMENTS
# --------------------------------------------------

validation_results = []

print("\n" + "=" * 65)
print("VALIDATION EXPERIMENTS")
print("=" * 65)

for name, pipeline in experiments.items():

    print(f"\nRunning: {name}")

    start_time = time.perf_counter()

    pipeline.fit(X_train, y_train)

    predictions = pipeline.predict(X_val)
    probabilities = pipeline.predict_proba(X_val)[:, 1]

    inference_start = time.perf_counter()

    pipeline.predict(X_val)

    inference_time = (
        time.perf_counter() - inference_start
    )

    accuracy = accuracy_score(y_val, predictions)
    precision = precision_score(
        y_val, predictions, zero_division=0
    )
    recall = recall_score(
        y_val, predictions, zero_division=0
    )
    f1 = f1_score(
        y_val, predictions, zero_division=0
    )
    roc_auc = roc_auc_score(y_val, probabilities)

    training_time = time.perf_counter() - start_time

    validation_results.append({
        "Experiment": name,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1": f1,
        "ROC_AUC": roc_auc,
        "Training_Time": training_time,
        "Inference_Time": inference_time,
    })

    print(f"Accuracy:  {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall:    {recall:.4f}")
    print(f"F1 Score:  {f1:.4f}")
    print(f"ROC-AUC:   {roc_auc:.4f}")
    print(f"Training:  {training_time:.2f} seconds")

# --------------------------------------------------
# 7. SELECT BEST MODEL USING VALIDATION F1
# --------------------------------------------------

validation_df = pd.DataFrame(validation_results)

validation_df = validation_df.sort_values(
    by="F1",
    ascending=False,
)

print("\n" + "=" * 65)
print("VALIDATION COMPARISON")
print("=" * 65)

print(validation_df.to_string(index=False))

best_name = validation_df.iloc[0]["Experiment"]

print("\nBest validation model based on F1-score:")
print(best_name)

# --------------------------------------------------
# 8. FINAL TRAINING ON TRAIN + VALIDATION
# --------------------------------------------------

X_train_final = pd.concat(
    [X_train, X_val],
    axis=0,
)

y_train_final = pd.concat(
    [y_train, y_val],
    axis=0,
)

final_results = []

print("\n" + "=" * 65)
print("FINAL TEST EVALUATION")
print("=" * 65)

for name, pipeline in experiments.items():

    print(f"\nFinal training: {name}")

    pipeline.fit(X_train_final, y_train_final)

    predictions = pipeline.predict(X_test)
    probabilities = pipeline.predict_proba(X_test)[:, 1]

    start_time = time.perf_counter()

    pipeline.predict(X_test)

    inference_time = time.perf_counter() - start_time

    accuracy = accuracy_score(y_test, predictions)
    precision = precision_score(
        y_test, predictions, zero_division=0
    )
    recall = recall_score(
        y_test, predictions, zero_division=0
    )
    f1 = f1_score(
        y_test, predictions, zero_division=0
    )
    roc_auc = roc_auc_score(y_test, probabilities)

    final_results.append({
        "Experiment": name,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1": f1,
        "ROC_AUC": roc_auc,
        "Inference_Time": inference_time,
    })

    # Save model separately
    safe_name = (
        name.lower()
        .replace(" + ", "_")
        .replace(" ", "_")
    )

    model_path = os.path.join(
        OUTPUT_DIR,
        safe_name + ".joblib",
    )

    joblib.dump(pipeline, model_path)

    print(f"Accuracy:  {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall:    {recall:.4f}")
    print(f"F1 Score:  {f1:.4f}")
    print(f"ROC-AUC:   {roc_auc:.4f}")

    print("\nClassification Report:")
    print(
        classification_report(
            y_test,
            predictions,
            zero_division=0,
        )
    )

    print("Confusion Matrix:")
    print(confusion_matrix(y_test, predictions))

# --------------------------------------------------
# 9. SAVE FINAL COMPARISON
# --------------------------------------------------

final_df = pd.DataFrame(final_results)

final_df = final_df.sort_values(
    by="F1",
    ascending=False,
)

results_path = os.path.join(
    OUTPUT_DIR,
    "advanced_model_comparison.csv",
)

final_df.to_csv(results_path, index=False)

validation_path = os.path.join(
    OUTPUT_DIR,
    "validation_comparison.csv",
)

validation_df.to_csv(validation_path, index=False)

# --------------------------------------------------
# 10. FINAL SUMMARY
# --------------------------------------------------

print("\n" + "=" * 65)
print("FINAL MODEL COMPARISON")
print("=" * 65)

print(final_df.to_string(index=False))

print("\nBest test F1-score:")
print(final_df.iloc[0]["Experiment"])

print("\nFiles saved successfully:")
print(OUTPUT_DIR)

print("\nAdvanced experiments completed!")

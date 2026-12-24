
from pathlib import Path
from time import perf_counter

import joblib
import matplotlib.pyplot as plt
import pandas as pd

from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
    precision_score,
    recall_score,
    f1_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier


# -------------------------------------------------
# 1. Paths and dataset loading
# -------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "dataset" / "water_potability.csv"
MODEL_DIR = BASE_DIR / "models"
MODEL_DIR.mkdir(exist_ok=True)

if not DATA_PATH.exists():
    raise FileNotFoundError(f"Dataset not found: {DATA_PATH}")

df = pd.read_csv(DATA_PATH)

print("\n========== DATASET OVERVIEW ==========")
print(df.head())
print("\nDataset shape:", df.shape)
print("\nColumn names:", df.columns.tolist())
print("\nDataset information:")
df.info()

print("\n========== DATA QUALITY CHECKS ==========")
print("\nMissing values:")
print(df.isnull().sum())
print("\nTotal missing values:", df.isnull().sum().sum())
print("\nDuplicate rows:", df.duplicated().sum())

if "Potability" not in df.columns:
    raise ValueError("Target column 'Potability' was not found.")

if df.shape[1] != 10:
    raise ValueError("Expected 9 features and 1 target.")

print("\nTarget class counts:")
print(df["Potability"].value_counts().sort_index())

print("\nTarget class percentages:")
print(
    (df["Potability"].value_counts(normalize=True).sort_index() * 100)
    .round(2)
)

# Plot target distribution
class_counts = df["Potability"].value_counts().sort_index()

plt.figure(figsize=(7, 5))
plt.bar(
    ["Not Potable (0)", "Potable (1)"],
    [class_counts.get(0, 0), class_counts.get(1, 0)]
)
plt.title("Water Potability Distribution")
plt.xlabel("Water Class")
plt.ylabel("Number of Samples")
plt.tight_layout()
plt.show()


# -------------------------------------------------
# 2. Separate features and target
# -------------------------------------------------
X = df.drop(columns=["Potability"])
y = df["Potability"]

print("\n========== FEATURES AND TARGET ==========")
print("X shape:", X.shape)
print("y shape:", y.shape)
print("Input features:", X.columns.tolist())


# -------------------------------------------------
# 3. Split dataset: 70% train, 15% validation, 15% test
# -------------------------------------------------
X_train, X_temp, y_train, y_temp = train_test_split(
    X,
    y,
    test_size=0.30,
    random_state=42,
    stratify=y
)

X_val, X_test, y_val, y_test = train_test_split(
    X_temp,
    y_temp,
    test_size=0.50,
    random_state=42,
    stratify=y_temp
)

print("\n========== DATA SPLIT ==========")
print("Training records:", len(X_train))
print("Validation records:", len(X_val))
print("Testing records:", len(X_test))


# -------------------------------------------------
# 4. Create two machine learning models
# -------------------------------------------------
models = {
    "Decision Tree": Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("model", DecisionTreeClassifier(random_state=42))
    ]),

    "Random Forest": Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("model", RandomForestClassifier(
            n_estimators=100,
            random_state=42,
            n_jobs=-1,
            class_weight="balanced"
        ))
    ])
}


# -------------------------------------------------
# 5. Train and compare using validation data
# -------------------------------------------------
print("\n========== VALIDATION RESULTS ==========")

validation_results = []

for model_name, pipeline in models.items():

    pipeline.fit(X_train, y_train)

    val_predictions = pipeline.predict(X_val)

    accuracy = accuracy_score(y_val, val_predictions)
    precision = precision_score(
        y_val, val_predictions, zero_division=0
    )
    recall = recall_score(
        y_val, val_predictions, zero_division=0
    )
    f1 = f1_score(
        y_val, val_predictions, zero_division=0
    )

    print(f"\n{model_name}")
    print(f"Accuracy:  {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall:    {recall:.4f}")
    print(f"F1-score:  {f1:.4f}")

    validation_results.append({
        "Model": model_name,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1-score": f1
    })

validation_df = pd.DataFrame(validation_results)

print("\nValidation comparison:")
print(validation_df.to_string(index=False))


# -------------------------------------------------
# 6. Retrain both models on training + validation data
# -------------------------------------------------
X_train_final = pd.concat([X_train, X_val])
y_train_final = pd.concat([y_train, y_val])

print("\n========== FINAL MODEL TRAINING ==========")

for model_name, pipeline in models.items():
    pipeline.fit(X_train_final, y_train_final)
    print(f"{model_name} trained on training + validation data.")


# -------------------------------------------------
# 7. Final evaluation using untouched test data
# -------------------------------------------------
print("\n========== FINAL TEST RESULTS ==========")

final_results = []

for model_name, pipeline in models.items():

    start_time = perf_counter()
    y_pred = pipeline.predict(X_test)
    inference_time = perf_counter() - start_time

    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(
        y_test, y_pred, zero_division=0
    )
    recall = recall_score(
        y_test, y_pred, zero_division=0
    )
    f1 = f1_score(
        y_test, y_pred, zero_division=0
    )

    print(f"\n========== {model_name.upper()} ==========")
    print(f"Accuracy:  {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall:    {recall:.4f}")
    print(f"F1-score:  {f1:.4f}")
    print(f"Prediction time: {inference_time:.6f} seconds")

    print("\nClassification report:")
    print(classification_report(
        y_test,
        y_pred,
        target_names=["Not Potable", "Potable"],
        zero_division=0
    ))

    cm = confusion_matrix(y_test, y_pred)

    print("Confusion matrix:")
    print(cm)

    display = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=["Not Potable", "Potable"]
    )

    display.plot()
    plt.title(f"{model_name} - Final Test Confusion Matrix")
    plt.tight_layout()
    plt.show()

    # Save final trained model
    safe_name = model_name.lower().replace(" ", "_")
    model_path = MODEL_DIR / f"{safe_name}.joblib"

    joblib.dump(pipeline, model_path)
    print(f"Model saved: {model_path}")

    final_results.append({
        "Model": model_name,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1-score": f1,
        "Inference time (seconds)": inference_time
    })


# -------------------------------------------------
# 8. Final model comparison
# -------------------------------------------------
results_df = pd.DataFrame(final_results)

print("\n========== FINAL MODEL COMPARISON ==========")
print(results_df.to_string(index=False))

results_path = MODEL_DIR / "model_comparison.csv"
results_df.to_csv(results_path, index=False)

print(f"\nComparison saved: {results_path}")

print("\nProject run completed successfully.")

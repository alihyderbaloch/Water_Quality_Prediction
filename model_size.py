from pathlib import Path
import pandas as pd

PROJECT = Path(__file__).resolve().parent
MODEL_DIR = PROJECT / "models"

model_files = [
    "decision_tree.joblib",
    "random_forest.joblib",
    "paper1_decision_tree.joblib",
    "paper2_random_forest.joblib",
]

rows = []

for filename in model_files:
    path = MODEL_DIR / filename

    if path.exists():
        size_bytes = path.stat().st_size
        rows.append({
            "Model File": filename,
            "Size (KB)": round(size_bytes / 1024, 2),
            "Size (MB)": round(size_bytes / (1024 * 1024), 4),
            "Status": "Found"
        })
    else:
        rows.append({
            "Model File": filename,
            "Size (KB)": None,
            "Size (MB)": None,
            "Status": "Not found"
        })

results = pd.DataFrame(rows)

print("\n========== MODEL SIZE COMPARISON ==========")
print(results.to_string(index=False))

output_path = MODEL_DIR / "model_size_comparison.csv"
results.to_csv(output_path, index=False)

print("\nSaved:", output_path)
print("\nIf a model says 'Not found', check that you ran main.py and paper_experiments.py.")

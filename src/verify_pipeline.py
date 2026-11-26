
from pathlib import Path
import json
import joblib
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = PROJECT_ROOT / "data" / "processed"
ARTIFACT_DIR = PROJECT_ROOT / "artifacts"

print("Loading saved artifacts...")

preprocessor = joblib.load(
    ARTIFACT_DIR / "preprocessing_pipeline.joblib"
)

model = joblib.load(
    ARTIFACT_DIR / "xgboost_final.joblib"
)

with open(ARTIFACT_DIR / "decision_threshold.json", "r") as file:
    threshold_data = json.load(file)

threshold = threshold_data["threshold"]

print("All artifacts loaded successfully!")
print("Decision threshold:", threshold)

print("\nLoading sample transactions...")

X_test = pd.read_csv(DATA_DIR / "X_test.csv")
sample = X_test.head(5).copy()

def clean_age(value):
    value = str(value).strip()

    if value in ["U", ""]:
        return -1

    try:
        return int(value)
    except ValueError:
        return -1

sample["age"] = sample["age"].apply(clean_age)

print("\nApplying preprocessing...")
transformed = preprocessor.transform(sample)

print("Transformed shape:", transformed.shape)

print("\nGenerating fraud predictions...")

probabilities = model.predict_proba(transformed)[:, 1]

predictions = (probabilities >= threshold).astype(int)

results = pd.DataFrame({
    "fraud_probability": probabilities,
    "predicted_class": predictions,
    "decision": [
        "FRAUD" if prediction == 1 else "LEGITIMATE"
        for prediction in predictions
    ]
})

print("\nPrediction results:")
print(results.to_string(index=False))

assert transformed.shape[1] == 72
assert len(predictions) == 5

print("\nCOMPLETE PREDICTION PIPELINE VERIFIED SUCCESSFULLY!")


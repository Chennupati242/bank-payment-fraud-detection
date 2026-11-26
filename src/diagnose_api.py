
from pathlib import Path
import json

import joblib
import numpy as np
import pandas as pd
import requests


# --------------------------------------------------
# 1. PROJECT PATHS
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = PROJECT_ROOT / "data" / "processed"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"

X_TEST_PATH = DATA_DIR / "X_test.csv"
Y_TEST_PATH = DATA_DIR / "y_test.csv"

PREPROCESSOR_PATH = ARTIFACTS_DIR / "preprocessing_pipeline.joblib"
MODEL_PATH = ARTIFACTS_DIR / "xgboost_final.joblib"
THRESHOLD_PATH = ARTIFACTS_DIR / "decision_threshold.json"

API_URL = "http://127.0.0.1:8000/predict"


# --------------------------------------------------
# 2. LOAD TEST DATA AND ARTIFACTS
# --------------------------------------------------

print("\nRUNNING UPDATED DIAGNOSTIC SCRIPT")
print("SCRIPT LOCATION:", Path(__file__).resolve())

X_test = pd.read_csv(X_TEST_PATH)
y_test = pd.read_csv(Y_TEST_PATH).iloc[:, 0].to_numpy()

preprocessor = joblib.load(PREPROCESSOR_PATH)
model = joblib.load(MODEL_PATH)

with open(THRESHOLD_PATH, "r") as file:
    threshold_data = json.load(file)

if isinstance(threshold_data, dict):
    threshold = float(
        threshold_data.get(
            "threshold",
            threshold_data.get("best_threshold")
        )
    )
else:
    threshold = float(threshold_data)

print("\nTEST DATA SHAPE:", X_test.shape)
print("MODEL PATH:", MODEL_PATH)
print("PREPROCESSOR PATH:", PREPROCESSOR_PATH)
print("DECISION THRESHOLD:", threshold)


# --------------------------------------------------
# 3. CLEAN AGE
# --------------------------------------------------

def clean_age(age):
    age = str(age).strip().strip("'").strip('"')

    if age in ["U", "", "None", "nan"]:
        return -1

    return int(age)


# --------------------------------------------------
# 4. SELECT 10 FRAUD TRANSACTIONS
# --------------------------------------------------

fraud_indices = np.where(y_test == 1)[0]

if len(fraud_indices) < 10:
    raise ValueError("Fewer than 10 fraud transactions found.")

selected_indices = fraud_indices[:10]

X_sample = X_test.iloc[selected_indices].copy()

print("\nSELECTED TRANSACTIONS:", len(X_sample))
print("SELECTED FRAUD CASES:", len(selected_indices))


# --------------------------------------------------
# 5. OFFLINE PREDICTIONS
# --------------------------------------------------

print("\nGENERATING OFFLINE PREDICTIONS...")

X_offline = X_sample.copy()
X_offline["age"] = X_offline["age"].apply(clean_age)

X_transformed = preprocessor.transform(X_offline)

# Match the dense feature format used during model training.
if hasattr(X_transformed, "toarray"):
    X_transformed = X_transformed.toarray()

X_transformed = pd.DataFrame(
    X_transformed,
    columns=preprocessor.get_feature_names_out()
)

offline_probabilities = model.predict_proba(
    X_transformed
)[:, 1]

print("OFFLINE PROBABILITIES:")
print(offline_probabilities)


# --------------------------------------------------
# 6. API PREDICTIONS
# --------------------------------------------------

print("\nSENDING THE SAME TRANSACTIONS TO FASTAPI...")

api_probabilities = []

for position, (_, row) in enumerate(X_sample.iterrows()):

    payload = {
        "step": int(row["step"]),
        "age": str(row["age"]),
        "gender": str(row["gender"]),
        "merchant": str(row["merchant"]),
        "category": str(row["category"]),
        "amount": float(row["amount"])
    }

    response = requests.post(
        API_URL,
        json=payload,
        timeout=10
    )

    response.raise_for_status()

    result = response.json()

    api_probability = float(result["fraud_probability"])
    api_probabilities.append(api_probability)

    print(
        f"Transaction {position + 1}: "
        f"Offline={offline_probabilities[position]:.10f}, "
        f"API={api_probability:.10f}"
    )

api_probabilities = np.array(api_probabilities)


# --------------------------------------------------
# 7. COMPARE PREDICTIONS
# --------------------------------------------------

differences = np.abs(
    offline_probabilities - api_probabilities
)

comparison = pd.DataFrame({
    "offline_probability": offline_probabilities,
    "api_probability": api_probabilities,
    "absolute_difference": differences
})

print("\n" + "=" * 60)
print("OFFLINE VS API PREDICTION COMPARISON")
print("=" * 60)

print(comparison.to_string(index=False))

print("\nMAXIMUM PROBABILITY DIFFERENCE:", np.max(differences))

offline_predictions = (
    offline_probabilities >= threshold
).astype(int)

api_predictions = (
    api_probabilities >= threshold
).astype(int)

print("\nOFFLINE FRAUD PREDICTIONS:", int(offline_predictions.sum()))
print("API FRAUD PREDICTIONS:", int(api_predictions.sum()))


# --------------------------------------------------
# 8. FINAL VERIFICATION
# --------------------------------------------------

print("\n" + "=" * 60)

if np.allclose(
    offline_probabilities,
    api_probabilities,
    atol=1e-6,
    rtol=1e-5
):
    print("SUCCESS: OFFLINE AND API PREDICTIONS MATCH.")
else:
    print("WARNING: OFFLINE AND API PREDICTIONS DO NOT MATCH.")
    print("\nPlease check the preprocessing and serving pipeline.")

print("=" * 60)

print("\nDIAGNOSTIC COMPLETED.")


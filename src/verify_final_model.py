
from pathlib import Path
import json

import joblib
import numpy as np
import pandas as pd

from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    average_precision_score,
    roc_auc_score
)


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


# --------------------------------------------------
# 2. LOAD TEST DATA
# --------------------------------------------------

print("\nLOADING TEST DATA...")

X_test = pd.read_csv(X_TEST_PATH)
y_test = pd.read_csv(Y_TEST_PATH).iloc[:, 0].to_numpy()

print("TEST DATA SHAPE:", X_test.shape)
print("TARGET SHAPE:", y_test.shape)


# --------------------------------------------------
# 3. LOAD MODEL ARTIFACTS
# --------------------------------------------------

print("\nLOADING MODEL ARTIFACTS...")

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

print("Preprocessor:", PREPROCESSOR_PATH)
print("Model:", MODEL_PATH)
print("Decision threshold:", threshold)


# --------------------------------------------------
# 4. CLEAN AGE
# --------------------------------------------------

def clean_age(age):
    age = str(age).strip().strip("'").strip('"')

    if age in ["U", "", "None", "nan"]:
        return -1

    return int(age)


X_test_processed = X_test.copy()
X_test_processed["age"] = (
    X_test_processed["age"].apply(clean_age)
)


# --------------------------------------------------
# 5. APPLY PREPROCESSING
# --------------------------------------------------

print("\nAPPLYING PREPROCESSING PIPELINE...")

X_test_transformed = preprocessor.transform(X_test_processed)

# Convert sparse matrix to dense format.
if hasattr(X_test_transformed, "toarray"):
    X_test_transformed = X_test_transformed.toarray()

# Preserve feature names and column order.
X_test_transformed = pd.DataFrame(
    X_test_transformed,
    columns=preprocessor.get_feature_names_out()
)

print("TRANSFORMED SHAPE:", X_test_transformed.shape)


# --------------------------------------------------
# 6. GENERATE PREDICTIONS
# --------------------------------------------------

print("\nGENERATING FINAL MODEL PREDICTIONS...")

probabilities = model.predict_proba(
    X_test_transformed
)[:, 1]

predictions = (
    probabilities >= threshold
).astype(int)


# --------------------------------------------------
# 7. EVALUATE MODEL
# --------------------------------------------------

print("\n" + "=" * 55)
print("FINAL MODEL EVALUATION")
print("=" * 55)

print("\nFRAUD CASES IN TEST SET:", int(np.sum(y_test == 1)))

print("\nCONFUSION MATRIX:")
print(confusion_matrix(y_test, predictions))

print("\nCLASSIFICATION REPORT:")
print(
    classification_report(
        y_test,
        predictions,
        zero_division=0
    )
)

print(
    "PR-AUC:",
    round(average_precision_score(y_test, probabilities), 4)
)

print(
    "ROC-AUC:",
    round(roc_auc_score(y_test, probabilities), 4)
)


# --------------------------------------------------
# 8. FRAUD PROBABILITY DISTRIBUTION
# --------------------------------------------------

fraud_probabilities = probabilities[y_test == 1]

print("\nFRAUD PROBABILITY DISTRIBUTION:")
print(pd.Series(fraud_probabilities).describe())


# --------------------------------------------------
# 9. COMPLETION
# --------------------------------------------------

print("\nFINAL MODEL VERIFICATION COMPLETED.")





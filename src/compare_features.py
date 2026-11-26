
from pathlib import Path
import joblib
import pandas as pd
import numpy as np

from sklearn.metrics import average_precision_score, roc_auc_score

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data" / "processed"
ARTIFACT_DIR = PROJECT_ROOT / "artifacts"

print("Loading datasets and saved artifacts...")

X_test = pd.read_csv(DATA_DIR / "X_test.csv")
X_test_engineered = pd.read_csv(
    DATA_DIR / "X_test_engineered.csv"
)
y_test = pd.read_csv(DATA_DIR / "y_test.csv").squeeze()

preprocessor = joblib.load(
    ARTIFACT_DIR / "preprocessing_pipeline.joblib"
)
model = joblib.load(
    ARTIFACT_DIR / "xgboost_final.joblib"
)

# Apply the same age cleaning used during feature engineering
def clean_age(value):
    value = str(value).strip()
    if value in ["U", ""]:
        return -1
    try:
        return int(value)
    except ValueError:
        return -1

X_test["age"] = X_test["age"].apply(clean_age)

print("\nGenerating features using saved preprocessing pipeline...")

transformed = preprocessor.transform(X_test)

if hasattr(transformed, "toarray"):
    transformed = transformed.toarray()

X_test_regenerated = pd.DataFrame(
    transformed,
    columns=preprocessor.get_feature_names_out()
)

print("\nFEATURE COMPARISON")
print("Original engineered shape:", X_test_engineered.shape)
print("Regenerated shape:", X_test_regenerated.shape)

print(
    "Column names identical:",
    list(X_test_engineered.columns) == list(X_test_regenerated.columns)
)

original_values = X_test_engineered.to_numpy()
regenerated_values = X_test_regenerated.to_numpy()

print(
    "Maximum feature difference:",
    np.max(np.abs(original_values - regenerated_values))
)

print(
    "Features exactly identical:",
    np.allclose(original_values, regenerated_values, atol=1e-10)
)

print("\nMODEL PREDICTION COMPARISON")

original_prob = model.predict_proba(
    X_test_engineered
)[:, 1]

regenerated_prob = model.predict_proba(
    X_test_regenerated
)[:, 1]

print(
    "Maximum probability difference:",
    np.max(np.abs(original_prob - regenerated_prob))
)

print("\nORIGINAL ENGINEERED FEATURES")
print("PR-AUC:", average_precision_score(y_test, original_prob))
print("ROC-AUC:", roc_auc_score(y_test, original_prob))

print("\nREGENERATED FEATURES")
print("PR-AUC:", average_precision_score(y_test, regenerated_prob))
print("ROC-AUC:", roc_auc_score(y_test, regenerated_prob))

print("\nFEATURE COMPARISON COMPLETED")

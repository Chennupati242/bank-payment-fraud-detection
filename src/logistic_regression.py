
from pathlib import Path

import pandas as pd
import joblib

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    average_precision_score,
    roc_auc_score
)

# Project paths
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data" / "processed"
MODEL_DIR = PROJECT_ROOT / "models"
REPORT_DIR = PROJECT_ROOT / "reports"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)

print("Loading training and testing datasets")

# Load original engineered datasets (before SMOTE)
X_train = pd.read_csv(DATA_DIR / "X_train_engineered.csv")
X_test = pd.read_csv(DATA_DIR / "X_test_engineered.csv")

y_train = pd.read_csv(DATA_DIR / "y_train.csv").squeeze()
y_test = pd.read_csv(DATA_DIR / "y_test.csv").squeeze()

print("Training shape:", X_train.shape)
print("Testing shape:", X_test.shape)

# Create Logistic Regression model
print("\nTraining Logistic Regression model")

model = LogisticRegression(
    class_weight="balanced",
    max_iter=1000,
    random_state=42
)

model.fit(X_train, y_train)

print("Model training completed!")

# Predictions
y_pred = model.predict(X_test)
y_prob = model.predict_proba(X_test)[:, 1]

# Evaluation
print("\nCONFUSION MATRIX")
print(confusion_matrix(y_test, y_pred))

print("\nCLASSIFICATION REPORT")
print(classification_report(y_test, y_pred, zero_division=0))

pr_auc = average_precision_score(y_test, y_prob)
roc_auc = roc_auc_score(y_test, y_prob)

print("PR-AUC:", round(pr_auc, 4))
print("ROC-AUC:", round(roc_auc, 4))

# Save trained model
model_path = MODEL_DIR / "logistic_regression.joblib"
joblib.dump(model, model_path)

print("\nModel saved at:", model_path)

# Save evaluation metrics
results = {
    "model": "Logistic Regression",
    "PR-AUC": pr_auc,
    "ROC-AUC": roc_auc
}

results_path = REPORT_DIR / "logistic_regression_results.csv"
pd.DataFrame([results]).to_csv(results_path, index=False)

print("Evaluation results saved at:", results_path)

print("\nLOGISTIC REGRESSION COMPLETED!")


from pathlib import Path
import json

import pandas as pd
import joblib

from xgboost import XGBClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    precision_recall_curve,
    classification_report,
    confusion_matrix,
    average_precision_score,
    roc_auc_score,
    f1_score
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data" / "processed"
MODEL_DIR = PROJECT_ROOT / "models"
REPORT_DIR = PROJECT_ROOT / "reports"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)

print("Loading original engineered datasets")

X = pd.read_csv(DATA_DIR / "X_train_engineered.csv")
y = pd.read_csv(DATA_DIR / "y_train.csv").squeeze()

X_test = pd.read_csv(DATA_DIR / "X_test_engineered.csv")
y_test = pd.read_csv(DATA_DIR / "y_test.csv").squeeze()

# Split training data into model-training and validation sets
X_train, X_val, y_train, y_val = train_test_split(
    X,
    y,
    test_size=0.20,
    stratify=y,
    random_state=42
)

print("Training subset:", X_train.shape)
print("Validation subset:", X_val.shape)
print("Final test set:", X_test.shape)

# Calculate class imbalance weight
negative_count = (y_train == 0).sum()
positive_count = (y_train == 1).sum()
scale_weight = negative_count / positive_count

print("\nScale positive weight:", round(scale_weight, 2))

# Train validation model
print("\nTraining XGBoost validation model")

validation_model = XGBClassifier(
    n_estimators=300,
    max_depth=6,
    learning_rate=0.1,
    subsample=0.8,
    colsample_bytree=0.8,
    scale_pos_weight=scale_weight,
    eval_metric="logloss",
    random_state=42,
    n_jobs=-1
)

validation_model.fit(X_train, y_train)

# Find the best F1 threshold on validation data
val_prob = validation_model.predict_proba(X_val)[:, 1]

precision, recall, thresholds = precision_recall_curve(
    y_val, val_prob
)

f1_scores = (
    2 * precision[:-1] * recall[:-1]
    / (precision[:-1] + recall[:-1] + 1e-10)
)

best_index = f1_scores.argmax()
best_threshold = float(thresholds[best_index])

print("\nVALIDATION RESULTS")
print("Best threshold:", round(best_threshold, 4))
print("Validation precision:", round(precision[best_index], 4))
print("Validation recall:", round(recall[best_index], 4))
print("Validation F1-score:", round(f1_scores[best_index], 4))

# Retrain the final model on the complete training dataset
print("\nTraining final XGBoost model on full training data")

full_negative = (y == 0).sum()
full_positive = (y == 1).sum()
full_scale_weight = full_negative / full_positive

final_model = XGBClassifier(
    n_estimators=300,
    max_depth=6,
    learning_rate=0.1,
    subsample=0.8,
    colsample_bytree=0.8,
    scale_pos_weight=full_scale_weight,
    eval_metric="logloss",
    random_state=42,
    n_jobs=-1
)

final_model.fit(X, y)

# Evaluate once on the untouched test set
test_prob = final_model.predict_proba(X_test)[:, 1]
test_pred = (test_prob >= best_threshold).astype(int)

print("\nFINAL TEST RESULTS AT TUNED THRESHOLD")
print("Threshold:", round(best_threshold, 4))

print("\nCONFUSION MATRIX")
print(confusion_matrix(y_test, test_pred))

print("\nCLASSIFICATION REPORT")
print(classification_report(y_test, test_pred, zero_division=0))

print("PR-AUC:", round(average_precision_score(y_test, test_prob), 4))
print("ROC-AUC:", round(roc_auc_score(y_test, test_prob), 4))

print("Test F1-score:", round(f1_score(y_test, test_pred), 4))

# Save final model and threshold
joblib.dump(final_model, MODEL_DIR / "xgboost_final.joblib")

with open(MODEL_DIR / "decision_threshold.json", "w") as file:
    json.dump({"threshold": best_threshold}, file, indent=4)

print("\nFinal model and threshold saved successfully!")
print("\nTHRESHOLD TUNING COMPLETED!")

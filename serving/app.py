
import json
from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException

from serving.schemas import TransactionRequest, TransactionResponse


# --------------------------------------------------
# 1. PROJECT PATHS
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"

PREPROCESSOR_PATH = ARTIFACTS_DIR / "preprocessing_pipeline.joblib"
MODEL_PATH = ARTIFACTS_DIR / "xgboost_final.joblib"
THRESHOLD_PATH = ARTIFACTS_DIR / "decision_threshold.json"


# --------------------------------------------------
# 2. LOAD MODEL ARTIFACTS
# --------------------------------------------------

preprocessor = joblib.load(PREPROCESSOR_PATH)
model = joblib.load(MODEL_PATH)

with open(THRESHOLD_PATH, "r") as file:
    threshold_data = json.load(file)

# Support either a JSON number or a JSON object containing
# the threshold value.
if isinstance(threshold_data, dict):
    threshold = float(
        threshold_data.get(
            "threshold",
            threshold_data.get("best_threshold")
        )
    )
else:
    threshold = float(threshold_data)


# --------------------------------------------------
# 3. INITIALIZE FASTAPI
# --------------------------------------------------

app = FastAPI(
    title="Bank Payment Fraud Detection API",
    description=(
        "An ML-powered API that predicts the probability "
        "of a bank payment transaction being fraudulent."
    ),
    version="1.0.0"
)


# --------------------------------------------------
# 4. DATA CLEANING
# --------------------------------------------------

def clean_age(age: str) -> int:
    """
    Convert the age category into the numeric format
    used during model training.
    """
    age = str(age).strip().strip("'").strip('"')

    if age in ["U", "", "None", "nan"]:
        return -1

    return int(age)


# --------------------------------------------------
# 5. ROOT ENDPOINT
# --------------------------------------------------

@app.get("/")
def home():
    return {
        "message": "Bank Payment Fraud Detection API is running",
        "version": "1.0.0",
        "docs": "/docs"
    }


# --------------------------------------------------
# 6. HEALTH CHECK ENDPOINT
# --------------------------------------------------

@app.get("/health")
def health_check():
    return {
        "status": "healthy",
        "model_loaded": model is not None,
        "preprocessor_loaded": preprocessor is not None,
        "threshold": threshold
    }


# --------------------------------------------------
# 7. FRAUD PREDICTION ENDPOINT
# --------------------------------------------------

@app.post(
    "/predict",
    response_model=TransactionResponse
)
def predict_fraud(transaction: TransactionRequest):

    try:
        # Convert incoming request into a DataFrame.
        input_data = pd.DataFrame(
            [{
                "step": transaction.step,
                "age": clean_age(transaction.age),
                "gender": transaction.gender,
                "merchant": transaction.merchant,
                "category": transaction.category,
                "amount": transaction.amount
            }]
        )

        # Apply the fitted preprocessing pipeline.
        transformed_data = preprocessor.transform(input_data)

        # IMPORTANT:
        # Convert sparse output into a dense array.
        # The XGBoost model was trained using dense features.
        if hasattr(transformed_data, "toarray"):
            transformed_data = transformed_data.toarray()

        # Preserve the exact feature names and column order.
        transformed_data = pd.DataFrame(
            transformed_data,
            columns=preprocessor.get_feature_names_out()
        )

        # Generate fraud probability.
        fraud_probability = float(
            model.predict_proba(transformed_data)[0][1]
        )

        # Apply the validation-selected decision threshold.
        predicted_class = int(
            fraud_probability >= threshold
        )

        decision = (
            "FRAUD"
            if predicted_class == 1
            else "LEGITIMATE"
        )

        return TransactionResponse(
            fraud_probability=fraud_probability,
            predicted_class=predicted_class,
            decision=decision,
            threshold=threshold
        )

    except Exception:
        raise HTTPException(
            status_code=500,
            detail="Prediction service temporarily unavailable. Please retry later."
        )
        

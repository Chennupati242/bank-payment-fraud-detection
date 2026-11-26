
from pathlib import Path
import time
import requests
import pandas as pd
from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    average_precision_score
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data" / "processed"
REPORT_DIR = PROJECT_ROOT / "reports"

API_URL = "http://127.0.0.1:8000/predict"

print("Loading held-out test data...")

X_test = pd.read_csv(DATA_DIR / "X_test.csv")
y_test = pd.read_csv(DATA_DIR / "y_test.csv").squeeze()

# Select 100 transactions, including both classes
test_data = X_test.copy()
test_data["fraud"] = y_test.values

legitimate = test_data[test_data["fraud"] == 0].sample(
    n=90, random_state=42
)

fraudulent = test_data[test_data["fraud"] == 1].sample(
    n=10, random_state=42
)

sample = pd.concat([legitimate, fraudulent]).sample(
    frac=1, random_state=42
)
print("Transactions selected:", len(sample))
print("Legitimate:", (sample["fraud"] == 0).sum())
print("Fraudulent:", (sample["fraud"] == 1).sum())

actual = []
predicted = []
probabilities = []

print("\nSending transactions to API...")

start_time = time.perf_counter()

for _, row in sample.iterrows():

    payload = {
        "step": int(row["step"]),
        "age": str(row["age"]),
        "gender": str(row["gender"]),
        "merchant": str(row["merchant"]),
        "category": str(row["category"]),
        "amount": float(row["amount"])
    }

    response = requests.post(API_URL, json=payload, timeout=10)
    response.raise_for_status()

    result = response.json()

    actual.append(int(row["fraud"]))
    predicted.append(result["predicted_class"])
    probabilities.append(result["fraud_probability"])

end_time = time.perf_counter()

# Evaluation
print("\nAPI TESTING COMPLETED")

print("\nConfusion Matrix:")
print(confusion_matrix(actual, predicted))

print("\nClassification Report:")
print(classification_report(actual, predicted, zero_division=0))

print(
    "\nPR-AUC:",
    round(average_precision_score(actual, probabilities), 4)
)

print("\nTotal requests:", len(sample))
print("Total elapsed time:", round(end_time - start_time, 3), "seconds")
print(
    "Average response time:",
    round((end_time - start_time) / len(sample) * 1000, 2),
    "ms/request"
)

# Save detailed results
REPORT_DIR.mkdir(parents=True, exist_ok=True)

results = pd.DataFrame({
    "actual": actual,
    "predicted": predicted,
    "fraud_probability": probabilities
})

results.to_csv(REPORT_DIR / "api_test_results.csv", index=False)

print("\nResults saved to reports/api_test_results.csv")

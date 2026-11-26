# Bank Payment Fraud Detection — Mini Production ML System

## 1. Project Overview

This project develops a machine learning system to identify potentially fraudulent bank payment transactions. It covers the end-to-end machine learning workflow, including data exploration, preprocessing, feature engineering, handling class imbalance, model training, evaluation, and API-based deployment.

The final solution uses an XGBoost classifier and a tuned decision threshold to classify transactions as **FRAUD** or **LEGITIMATE**. A FastAPI application exposes the trained model through a prediction endpoint.

### Objectives

- Understand transaction patterns and identify fraud-related characteristics.
- Prepare and transform transaction data for machine learning.
- Compare Logistic Regression, Random Forest, and XGBoost models.
- Address severe class imbalance.
- Select a decision threshold using validation data.
- Serve predictions through a REST API.
- Test the API and measure inference performance.

## 2. Dataset

**Dataset:** BankSim — Synthetic Bank Payments Dataset

**File:** `bs140513_032310.csv`

The dataset contains synthetic bank payment transactions with the following fields:

| Feature | Description |
|---|---|
| `step` | Simulation time step |
| `customer` | Customer identifier |
| `age` | Customer age category |
| `gender` | Customer gender category |
| `zipcodeOri` | Origin ZIP code |
| `merchant` | Merchant identifier |
| `zipMerchant` | Merchant ZIP code |
| `category` | Transaction category |
| `amount` | Transaction amount |
| `fraud` | Target label: 0 = legitimate, 1 = fraud |

### Dataset Summary

- Total transactions: 594,643
- Legitimate transactions: 587,443
- Fraudulent transactions: 7,200
- Fraud rate: approximately 1.21%
- Number of original columns: 10
- Missing values: 0
- Duplicate rows: 0

The dataset is highly imbalanced, with legitimate transactions substantially outnumbering fraudulent transactions.

### Data Attribution

The BankSim dataset originates from the work of the original dataset creators (TESTIMON @ NTNU). The downloaded copy used in this project was obtained through a public GitHub mirror maintained by `prinz-nussknacker`.

The dataset is associated with the **Creative Commons Attribution-NonCommercial-ShareAlike 4.0 International (CC BY-NC-SA 4.0)** licence. Refer to the original dataset source and licence when redistributing or reusing the data.

## 3. Exploratory Data Analysis

Exploratory Data Analysis (EDA) was performed to understand the dataset, target distribution, transaction amounts, and category-level fraud patterns.

Key observations:

- Fraudulent transactions represent approximately 1.21% of all transactions.
- Fraudulent transactions have substantially higher transaction amounts than legitimate transactions.
- Fraud rates vary considerably across transaction categories.
- The dataset's class imbalance makes accuracy alone an unsuitable measure of model performance.

The following visualisations were generated:

- Fraud and legitimate transaction distribution.
- Transaction amount comparison by fraud label.
- Fraud distribution across transaction categories.
- Fraud patterns across simulation time steps.
- Transaction amount distribution.
- Correlation matrix.

EDA figures are stored in `reports/figures/`.

## 4. Data Preprocessing and Feature Engineering

The preprocessing workflow includes:

1. Loading and inspecting the original dataset.
2. Cleaning categorical values by removing unnecessary quotation marks and whitespace.
3. Checking missing values and duplicate records.
4. Removing constant ZIP-code columns.
5. Removing the customer identifier from the model features.
6. Separating the target variable (`fraud`) from input features.
7. Performing a stratified 80:20 train-test split using random state 42.

The model uses six input features:

- `step`
- `age`
- `gender`
- `merchant`
- `category`
- `amount`

Feature engineering includes:

- Handling unknown age values.
- Median imputation and standardisation of numerical features.
- Most-frequent imputation and one-hot encoding of categorical features.
- Fitting the preprocessing pipeline on training data and applying it to test data.

The transformed dataset contains 72 features.

The fitted preprocessing pipeline is saved as `artifacts/preprocessing_pipeline.joblib`.

## 5. Handling Class Imbalance

The original training data has a substantial imbalance:

- Legitimate training transactions: 469,954
- Fraudulent training transactions: 5,760
- Approximate imbalance ratio: 81.59:1

SMOTE was explored as an experimental approach to address class imbalance. It was applied only to the training data; the test data was left unchanged.

The primary model comparisons used class weighting or XGBoost's `scale_pos_weight` parameter rather than relying on the SMOTE-transformed data.

## 6. Model Development

Three classification algorithms were trained and evaluated:

1. Logistic Regression
2. Random Forest
3. XGBoost

### Model Comparison

The following results were obtained on the held-out test set using the default classification threshold for each model.

| Model | Precision | Recall | F1-score | PR-AUC | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Logistic Regression | 0.27 | 0.98 | 0.43 | 0.8773 | 0.9975 |
| Random Forest | 0.45 | 0.94 | 0.61 | 0.8774 | 0.9971 |
| XGBoost | 0.42 | 0.96 | 0.58 | 0.8937 | 0.9976 |

XGBoost achieved the highest PR-AUC and ROC-AUC among the default-threshold models.

### Decision Threshold Tuning

Because fraud detection involves a trade-off between false positives and false negatives, the XGBoost decision threshold was tuned using a separate validation set.

The threshold was selected by maximising validation F1-score. The final model was then retrained on the full training set and evaluated once on the untouched test set.

**Selected threshold:** approximately 0.9711

### Final XGBoost Test Results

| Metric | Result |
|---|---:|
| Precision | 0.82 |
| Recall | 0.81 |
| F1-score | 0.8123 |
| PR-AUC | 0.8937 |
| ROC-AUC | 0.9976 |

Confusion matrix:

| | Predicted legitimate | Predicted fraud |
|---|---:|---:|
| Actual legitimate | 117,230 | 259 |
| Actual fraud | 278 | 1,162 |

The tuned threshold reduces false positives compared with the default-threshold XGBoost model, while retaining substantial fraud detection capability.

The selected threshold is an experimental operating point based on validation F1-score. A real banking deployment would require business-cost analysis and approval before adopting a production threshold.

## 7. Production System Design

The trained model is served through a FastAPI application.

### Architecture

1. A transaction is submitted to the API.
2. The request is validated using Pydantic.
3. The saved preprocessing pipeline transforms the transaction.
4. The trained XGBoost model generates a fraud probability.
5. The probability is compared with the selected decision threshold.
6. The API returns the probability, predicted class, decision, and threshold.

### API Endpoints

| Endpoint | Method | Purpose |
|---|---|---|
| `/` | GET | API information |
| `/health` | GET | Service and model health check |
| `/predict` | POST | Predict transaction fraud probability |

### Example Prediction Request

```json
{
  "step": 100,
  "age": "3",
  "gender": "F",
  "merchant": "M1823072687",
  "category": "es_health",
  "amount": 250.0
}
```

### Running the API

Activate the project virtual environment and install the dependencies:

```bash
pip install -r requirements.txt
```

Start the API:

```bash
python -m uvicorn serving.app:app --reload
```

The API is available locally at:

`http://127.0.0.1:8000`

Interactive API documentation is available at:

`http://127.0.0.1:8000/docs`

## 8. API Testing and Benchmarking

Automated tests were implemented using Pytest and FastAPI TestClient.


The test suite covers:

- API health check and root endpoint.
- Valid transaction prediction.
- Missing required fields.
- Unseen merchant and category values.
- Extreme transaction amounts.
- Malformed JSON requests.
- Invalid negative step values.
- Zero and negative transaction amounts.

Automated test result: **11 passed**.

Offline model predictions were also compared against API predictions for identical transactions. The maximum absolute difference was 0.0, confirming that the API applies the same preprocessing and model inference logic.


### API Benchmark

A local sequential benchmark was performed using 500 test transactions, following 10 warm-up requests.

| Benchmark metric | Result |
|---|---:|
| Measured requests | 500 |
| Successful requests | 500 |
| Failed requests | 0 |
| Success rate | 100% |
| Average latency | 6.491 ms |
| p50 latency | 6.325 ms |
| p95 latency | 7.144 ms |
| p99 latency | 8.645 ms |
| Throughput | 152.18 requests/second |

These measurements represent a local sequential benchmark, not a concurrent production load test. Actual deployment performance will depend on hardware, concurrency, network conditions, and infrastructure.

## 9. Production Monitoring and Future Improvements

A real-world fraud detection service should be monitored continuously.

Recommended monitoring areas include:

- **Data quality:** missing values, invalid amounts, unexpected categories, and schema changes.
- **Data drift:** changes in transaction amounts, merchant patterns, and category distributions.
- **Prediction monitoring:** fraud probability distribution and changes in predicted fraud rates.
- **Model performance:** precision, recall, F1-score, and PR-AUC once verified fraud labels become available.
- **API performance:** latency percentiles, throughput, error rates, and service availability.
- **Threshold review:** periodically evaluate the cost of false positives and false negatives.

Potential future improvements include:

- Testing additional gradient boosting and anomaly detection approaches.
- Evaluating time-based validation to better represent future transactions.
- Conducting concurrent load testing.
- Introducing model versioning and automated retraining.
- Integrating human review for high-risk transactions.
- Evaluating threshold selection using financial loss and operational costs.

## 10. Project Structure

```text
BITS_MLME_GRADED_ASSIGNMENT_1/
├── artifacts/
│   ├── xgboost_final.joblib
│   ├── preprocessing_pipeline.joblib
│   └── decision_threshold.json
├── data/
│   ├── raw/
│   └── processed/
├── models/
├── reports/
│   ├── figures/
│   ├── api_benchmark_results.json
│   └── model result files
├── serving/
│   ├── app.py
│   └── schemas.py
├── src/
│   ├── preprocessing.py
│   ├── feature_engineering.py
│   ├── class_imbalance.py
│   ├── logistic_regression.py
│   ├── random_forest.py
│   ├── xgboost_model.py
│   ├── threshold_tuning.py
│   ├── verify_final_model.py
│   └── diagnose_api.py
├── tests/
│   ├── test_schemas.py
│   └── test_inference.py
├── benchmark.py
├── requirements.txt
└── README.md
```

## 11. Conclusion

This project demonstrates an end-to-end machine learning workflow for synthetic bank payment fraud detection. It addresses severe class imbalance, compares multiple classification algorithms, tunes the decision threshold using validation data, and deploys the final model through a FastAPI service.

The final XGBoost model achieved an F1-score of 0.8123 and PR-AUC of 0.8937 on the held-out test set. The API passed all eight automated tests and achieved a 100% success rate in a 500-request local sequential benchmark.

The system provides a foundation for further development into a monitored and scalable fraud detection service.

---

**Project type:** Machine Learning Model Engineering  
**Application:** Bank Payment Fraud Detection  
**Model:** XGBoost  
**API framework:** FastAPI  
**Testing framework:** Pytest  
**Dataset:** BankSim Synthetic Bank Payments Dataset

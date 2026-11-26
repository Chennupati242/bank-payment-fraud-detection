
# Production Monitoring and Reliability Strategy

## 1. Data Drift Monitoring

Population Stability Index (PSI) will be used to compare incoming transaction feature distributions against the training data reference distribution.

Proposed interpretation thresholds:

- PSI < 0.10: Stable distribution.
- PSI between 0.10 and 0.20: Moderate drift; investigate and monitor.
- PSI > 0.20: Significant drift; trigger an investigation.

PSI will be monitored for transaction amount, transaction step, age, and important categorical features.

## 2. Feature Distribution Monitoring

The Kolmogorov–Smirnov (KS) test will compare numerical feature distributions between training and incoming production data.

A statistically significant change (p-value < 0.01) will trigger investigation. Statistical significance will be considered alongside the magnitude of the distribution change and persistence across monitoring windows.

## 3. System Health Monitoring

The following operational metrics will be tracked:

- API request latency: p50, p95 and p99.
- Request success and failure rates.
- API availability.
- Prediction request volume.
- Invalid input and schema validation errors.

The current local benchmark provides a baseline:
- 500 requests.
- 100% successful responses.
- Average latency: 6.491 ms.
- p95 latency: 7.144 ms.
- p99 latency: 8.645 ms.
- Throughput: 152.18 sequential requests per second.

These measurements are from a local sequential benchmark, not a concurrent production load test.

## 4. Model Performance Monitoring

Once ground-truth fraud labels become available, the following metrics will be evaluated:

- Fraud precision.
- Fraud recall.
- F1-score.
- Precision–Recall AUC.
- Confusion matrix.

Performance will be compared against the validation and test baselines.

## 5. Retraining Strategy

Model retraining will be considered when:
- Significant feature drift persists across monitoring windows.
- Fraud precision or recall degrades materially.
- New labelled transactions indicate that the model no longer meets its operational requirements.

Drift alone will not automatically trigger retraining. Retraining will require investigation, labelled data, and validation before deployment.

## 6. Reliability and Failure Handling

The API validates incoming requests using Pydantic schemas.

- Invalid requests return HTTP 422.
- Prediction failures return HTTP 500 with a generic error message.
- The API does not generate a default prediction when inference fails.
- In a production banking environment, failed predictions should be routed to an approved manual-review or transaction-handling process.

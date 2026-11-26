
import time
import json
import statistics
from pathlib import Path

import numpy as np
import pandas as pd
import requests



# 1. CONFIGURATION

PROJECT_ROOT = Path(__file__).resolve().parent

DATA_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "X_test.csv"
)

API_URL = "http://127.0.0.1:8000/predict"

NUM_REQUESTS = 500
WARMUP_REQUESTS = 10


# 2. LOAD TEST DATA


print("\nLOADING TEST DATA...")

X_test = pd.read_csv(DATA_PATH)

# Use a reproducible sample of 500 transactions.
if len(X_test) < NUM_REQUESTS:
    raise ValueError("Test dataset contains fewer than 500 rows.")

sample = X_test.sample(
    n=NUM_REQUESTS,
    random_state=42
).reset_index(drop=True)

print("Transactions selected:", len(sample))



# 3. PREPARE API PAYLOAD


def create_payload(row):

    return {
        "step": int(row["step"]),
        "age": str(row["age"]),
        "gender": str(row["gender"]),
        "merchant": str(row["merchant"]),
        "category": str(row["category"]),
        "amount": float(row["amount"])
    }


# 4. CHECK API HEALTH


print("\nCHECKING API HEALTH")

health_response = requests.get(
    "http://127.0.0.1:8000/health",
    timeout=10
)

health_response.raise_for_status()

print("API HEALTH:", health_response.json())

# 5. WARM-UP REQUESTS


print("\nRUNNING WARM-UP REQUESTS")

for i in range(WARMUP_REQUESTS):

    payload = create_payload(sample.iloc[i])

    response = requests.post(
        API_URL,
        json=payload,
        timeout=10
    )

    response.raise_for_status()

print("Warm-up completed:", WARMUP_REQUESTS)


# 6. BENCHMARK


print("\nSTARTING API BENCHMARK...")
print("Total measured requests:", NUM_REQUESTS)

latencies = []
successful_requests = 0
failed_requests = 0

start_time = time.perf_counter()

for i in range(NUM_REQUESTS):

    payload = create_payload(sample.iloc[i])

    request_start = time.perf_counter()

    try:
        response = requests.post(
            API_URL,
            json=payload,
            timeout=10
        )

        request_end = time.perf_counter()

        latency_ms = (
            request_end - request_start
        ) * 1000

        if response.status_code == 200:
            successful_requests += 1
            latencies.append(latency_ms)
        else:
            failed_requests += 1

    except requests.RequestException as error:
        failed_requests += 1
        print(f"Request {i + 1} failed: {error}")

end_time = time.perf_counter()

total_time = end_time - start_time



# 7. CALCULATE PERFORMANCE METRICS


if not latencies:
    raise RuntimeError("No successful requests. Benchmark failed.")

latencies = np.array(latencies)

average_latency = np.mean(latencies)
median_latency = np.percentile(latencies, 50)
p95_latency = np.percentile(latencies, 95)
p99_latency = np.percentile(latencies, 99)

throughput = successful_requests / total_time

success_rate = (
    successful_requests / NUM_REQUESTS
) * 100



# 8. DISPLAY RESULTS



print("BANK PAYMENT FRAUD DETECTION API BENCHMARK")


print("\nREQUEST STATISTICS")

print("Total requests:", NUM_REQUESTS)
print("Successful requests:", successful_requests)
print("Failed requests:", failed_requests)
print("Success rate:", round(success_rate, 2), "%")

print("\nLATENCY METRICS")

print("Average latency:", round(average_latency, 3), "ms")
print("p50 latency:", round(median_latency, 3), "ms")
print("p95 latency:", round(p95_latency, 3), "ms")
print("p99 latency:", round(p99_latency, 3), "ms")

print("\nTHROUGHPUT")

print("Total benchmark time:", round(total_time, 3), "seconds")
print("Requests per second:", round(throughput, 2))

print("\nBENCHMARK COMPLETED SUCCESSFULLY")


# 9. SAVE RESULTS


REPORTS_DIR = PROJECT_ROOT / "reports"
REPORTS_DIR.mkdir(exist_ok=True)

results = {
    "total_requests": NUM_REQUESTS,
    "warmup_requests": WARMUP_REQUESTS,
    "successful_requests": successful_requests,
    "failed_requests": failed_requests,
    "success_rate_percent": round(success_rate, 3),
    "average_latency_ms": round(average_latency, 3),
    "p50_latency_ms": round(median_latency, 3),
    "p95_latency_ms": round(p95_latency, 3),
    "p99_latency_ms": round(p99_latency, 3),
    "total_time_seconds": round(total_time, 3),
    "throughput_requests_per_second": round(throughput, 3)
}

output_path = REPORTS_DIR / "api_benchmark_results.json"

with open(output_path, "w") as file:
    json.dump(results, file, indent=4)

print("\nResults saved to:", output_path)

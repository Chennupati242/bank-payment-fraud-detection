
from fastapi.testclient import TestClient
from serving.app import app

client = TestClient(app)


def test_health_endpoint():
    response = client.get("/health")
    assert response.status_code == 200


def test_home_endpoint():
    response = client.get("/")
    assert response.status_code == 200


def test_valid_prediction():
    payload = {
        "step": 100,
        "age": "3",
        "gender": "F",
        "merchant": "M1823072687",
        "category": "es_health",
        "amount": 250.0
    }
    response = client.post("/predict", json=payload)
    assert response.status_code == 200
    assert "fraud_probability" in response.json()
    assert response.json()["predicted_class"] in [0, 1]


def test_missing_required_field():
    payload = {
        "step": 100,
        "age": "3",
        "gender": "F",
        "merchant": "M1823072687",
        "amount": 250.0
    }
    response = client.post("/predict", json=payload)
    assert response.status_code == 422


def test_unseen_category_and_merchant():
    payload = {
        "step": 100,
        "age": "3",
        "gender": "F",
        "merchant": "NEW_MERCHANT_999",
        "category": "es_new_category",
        "amount": 250.0
    }
    response = client.post("/predict", json=payload)
    assert response.status_code == 200


def test_extreme_transaction_amount():
    payload = {
        "step": 100,
        "age": "3",
        "gender": "F",
        "merchant": "M1823072687",
        "category": "es_health",
        "amount": 1000000.0
    }
    response = client.post("/predict", json=payload)
    assert response.status_code == 200


def test_malformed_input():
    response = client.post(
        "/predict",
        content='{"step": 100, "amount": }',
        headers={"Content-Type": "application/json"}
    )
    assert response.status_code == 422


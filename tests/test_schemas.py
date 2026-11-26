
import pytest
from pydantic import ValidationError

from serving.schemas import TransactionRequest


def test_valid_transaction():
    transaction = TransactionRequest(
        step=100,
        age="3",
        gender="F",
        merchant="M1823072687",
        category="es_health",
        amount=250.0
    )

    assert transaction.step == 100
    assert transaction.amount == 250.0


def test_negative_step_rejected():
    with pytest.raises(ValidationError):
        TransactionRequest(
            step=-1,
            age="3",
            gender="F",
            merchant="M1823072687",
            category="es_health",
            amount=250.0
        )


def test_zero_amount_rejected():
    with pytest.raises(ValidationError):
        TransactionRequest(
            step=100,
            age="3",
            gender="F",
            merchant="M1823072687",
            category="es_health",
            amount=0
        )


def test_negative_amount_rejected():
    with pytest.raises(ValidationError):
        TransactionRequest(
            step=100,
            age="3",
            gender="F",
            merchant="M1823072687",
            category="es_health",
            amount=-100
        )

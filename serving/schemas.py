
from pydantic import BaseModel, Field


class TransactionRequest(BaseModel):
    step: int = Field(..., ge=0, description="Transaction time step")
    age: str = Field(..., description="Customer age category, e.g. 4 or U")
    gender: str = Field(..., description="Customer gender category")
    merchant: str = Field(..., description="Merchant identifier")
    category: str = Field(..., description="Transaction category")
    amount: float = Field(..., gt=0, description="Transaction amount")


class TransactionResponse(BaseModel):
    fraud_probability: float
    predicted_class: int
    decision: str
    threshold: float

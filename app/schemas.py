from pydantic import BaseModel, Field


class LoanApplication(BaseModel):
    duration: float = Field(..., gt=0, description="Loan duration in months")
    credit_amount: float = Field(..., gt=0)
    installment_commitment: float
    residence_since: float
    age: float = Field(..., ge=18, le=100)
    existing_credits: float
    num_dependents: float


class PredictionResponse(BaseModel):
    default_probability: float
    prediction: int
    version: str
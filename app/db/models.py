from datetime import UTC, datetime

from sqlalchemy import Column, DateTime, Float, Integer, String

from app.db.database import Base


class PredictionLog(Base):
    __tablename__ = "prediction_logs"

    id = Column(Integer, primary_key=True, index=True)
    created_at = Column(
        DateTime, default=lambda: datetime.now(UTC), index=True
    )
    model_version = Column(String, index=True)

    # input features
    duration = Column(Float)
    credit_amount = Column(Float)
    installment_commitment = Column(Float)
    residence_since = Column(Float)
    age = Column(Float)
    existing_credits = Column(Float)
    num_dependents = Column(Float)

    # output
    default_probability = Column(Float)
    prediction = Column(Integer)
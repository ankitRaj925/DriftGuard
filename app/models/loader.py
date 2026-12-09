import joblib

from app.config import MODEL_PATH

FEATURES = [
    "duration",
    "credit_amount",
    "installment_commitment",
    "residence_since",
    "age",
    "existing_credits",
    "num_dependents",
]

_model = None


def get_model():
    """Load the model once, then reuse it from memory."""
    global _model
    if _model is None:
        _model = joblib.load(MODEL_PATH)
    return _model
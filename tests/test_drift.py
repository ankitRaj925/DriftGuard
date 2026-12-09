import numpy as np
import pandas as pd

from app.models.loader import FEATURES
from app.monitoring.drift import check_drift, psi


def make_data(n: int, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    return pd.DataFrame(
        {
            "duration": rng.integers(6, 48, n).astype(float),
            "credit_amount": rng.lognormal(8, 0.7, n),
            "installment_commitment": rng.integers(1, 5, n).astype(float),
            "residence_since": rng.integers(1, 5, n).astype(float),
            "age": rng.integers(20, 70, n).astype(float),
            "existing_credits": rng.integers(1, 4, n).astype(float),
            "num_dependents": rng.integers(1, 3, n).astype(float),
        }
    )[FEATURES]


def test_psi_is_near_zero_for_identical_data():
    data = make_data(1000, seed=1)
    assert psi(data["credit_amount"], data["credit_amount"]) < 0.01


def test_psi_is_large_for_shifted_data():
    data = make_data(1000, seed=1)
    shifted = data["credit_amount"] * 2.5
    assert psi(data["credit_amount"], shifted) > 0.2


def test_no_drift_on_same_distribution():
    reference = make_data(800, seed=1)
    current = make_data(200, seed=2)
    result = check_drift(reference, current)
    assert result["dataset_drift"] is False
    assert result["drift_share"] == 0.0


def test_drift_detected_on_shifted_data():
    reference = make_data(800, seed=1)
    current = make_data(200, seed=2)
    current["credit_amount"] *= 2.5
    current["age"] = (current["age"] - 10).clip(lower=18)
    current["duration"] *= 1.6

    result = check_drift(reference, current)
    assert result["dataset_drift"] is True
    assert result["features"]["credit_amount"]["drifted"] is True
    assert result["features"]["residence_since"]["drifted"] is False


def test_result_has_expected_structure():
    result = check_drift(make_data(800, seed=1), make_data(200, seed=2))
    assert set(result) == {"features", "drift_share", "dataset_drift", "n_current"}
    assert set(result["features"]) == set(FEATURES)
    assert result["n_current"] == 200
import argparse

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp
from sqlalchemy import text

from app.db.database import engine
from app.models.loader import FEATURES

REFERENCE_PATH = "data/reference.csv"

PSI_THRESHOLD = 0.2         # >0.2 indicates a significant shift
KS_PVALUE_THRESHOLD = 0.05  # p-value below this means distributions differ
DATASET_DRIFT_SHARE = 0.3   # share of drifted features above which the dataset is "drifted"


def psi(reference: pd.Series, current: pd.Series, bins: int = 10) -> float:
    """Population Stability Index: how much current shifted within reference bins."""
    edges = np.unique(np.quantile(reference, np.linspace(0, 1, bins + 1)))
    edges[0], edges[-1] = -np.inf, np.inf

    ref_pct = np.histogram(reference, bins=edges)[0] / len(reference)
    cur_pct = np.histogram(current, bins=edges)[0] / len(current)

    ref_pct = np.clip(ref_pct, 1e-4, None)  # avoid log(0)
    cur_pct = np.clip(cur_pct, 1e-4, None)
    return float(np.sum((cur_pct - ref_pct) * np.log(cur_pct / ref_pct)))


def check_drift(reference: pd.DataFrame, current: pd.DataFrame) -> dict:
    features = {}
    for col in FEATURES:
        ks_stat, p_value = ks_2samp(reference[col], current[col])
        psi_value = psi(reference[col], current[col])
        features[col] = {
            "ks_stat": round(float(ks_stat), 3),
            "p_value": round(float(p_value), 4),
            "psi": round(psi_value, 3),
            "drifted": bool(p_value < KS_PVALUE_THRESHOLD and psi_value > PSI_THRESHOLD),
        }

    share = sum(f["drifted"] for f in features.values()) / len(FEATURES)
    return {
        "features": features,
        "drift_share": round(share, 2),
        "dataset_drift": share >= DATASET_DRIFT_SHARE,
        "n_current": len(current),
    }


def load_current(start_id: int, end_id: int) -> pd.DataFrame:
    query = text("SELECT * FROM prediction_logs WHERE id >= :a AND id <= :b")
    return pd.read_sql(query, engine, params={"a": start_id, "b": end_id})


def print_report(result: dict) -> None:
    print(f"\nRows checked: {result['n_current']}")
    print(f"{'feature':<24}{'KS':>8}{'p-value':>10}{'PSI':>8}  drift?")
    for name, f in result["features"].items():
        flag = "YES" if f["drifted"] else "-"
        print(f"{name:<24}{f['ks_stat']:>8}{f['p_value']:>10}{f['psi']:>8}  {flag}")
    print(f"\nDrifted features: {result['drift_share'] * 100:.0f}%")
    print("DATASET DRIFT:", "YES" if result["dataset_drift"] else "NO")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--start-id", type=int, required=True)
    parser.add_argument("--end-id", type=int, required=True)
    args = parser.parse_args()

    reference = pd.read_csv(REFERENCE_PATH)
    current = load_current(args.start_id, args.end_id)
    print_report(check_drift(reference, current))
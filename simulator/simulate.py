import argparse
import time

import pandas as pd
import requests

URL = "http://127.0.0.1:8000/predict"
REFERENCE_PATH = "data/reference.csv"


def make_batch(n: int, drift: bool) -> pd.DataFrame:
    """Sample random rows from reference data; shift values if drift is True."""
    ref = pd.read_csv(REFERENCE_PATH)
    batch = ref.sample(n=n, replace=True).reset_index(drop=True)

    if drift:
        batch["credit_amount"] = batch["credit_amount"] * 2.5  # loan amount increased significantly
        batch["age"] = (batch["age"] - 10).clip(lower=18)       # younger applicants
        batch["duration"] = batch["duration"] * 1.6             # longer loan duration

    return batch


def send(batch: pd.DataFrame, delay: float):
    ok = 0
    for _, row in batch.iterrows():
        payload = {k: float(v) for k, v in row.items()}
        r = requests.post(URL, json=payload, timeout=10)
        if r.status_code == 200:
            ok += 1
        else:
            print("Error:", r.status_code, r.text)
        time.sleep(delay)
    print(f"Sent {ok}/{len(batch)} requests")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["normal", "drift"], required=True)
    parser.add_argument("--n", type=int, default=200)
    parser.add_argument("--delay", type=float, default=0.02)
    args = parser.parse_args()

    print(f"Mode: {args.mode}, requests: {args.n}")
    send(make_batch(args.n, drift=(args.mode == "drift")), args.delay)
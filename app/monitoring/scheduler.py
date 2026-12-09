import time
from datetime import UTC, datetime, timedelta

import pandas as pd
from apscheduler.schedulers.background import BackgroundScheduler
from sqlalchemy import text

from app.alerts.notify import send_alert
from app.config import (
    ALERT_COOLDOWN_MINUTES,
    CHECK_INTERVAL_MINUTES,
    MIN_ROWS,
    WINDOW_SIZE,
)
from app.db.database import engine
from app.monitoring.drift import REFERENCE_PATH, check_drift
from app.monitoring.metrics import (
    ALERTS_TOTAL,
    CHECK_DURATION,
    CHECKS_TOTAL,
    DATASET_DRIFT,
    DRIFT_SHARE,
    FEATURE_KS,
    FEATURE_MEAN,
    FEATURE_PSI,
    FEATURE_PVALUE,
    LAST_CHECK_TS,
    WINDOW_ROWS,
)

_last_alert_time = None
_was_drifting = False
latest_result = None


def update_metrics(result: dict, current: pd.DataFrame) -> None:
    DATASET_DRIFT.set(1 if result["dataset_drift"] else 0)
    DRIFT_SHARE.set(result["drift_share"])
    WINDOW_ROWS.set(len(current))
    for name, f in result["features"].items():
        FEATURE_PSI.labels(feature=name).set(f["psi"])
        FEATURE_KS.labels(feature=name).set(f["ks_stat"])
        FEATURE_PVALUE.labels(feature=name).set(f["p_value"])
        FEATURE_MEAN.labels(feature=name).set(float(current[name].mean()))


def run_drift_check() -> dict | None:
    """Compares the last WINDOW_SIZE predictions against the reference data."""
    global _last_alert_time, _was_drifting, latest_result

    query = text("SELECT * FROM prediction_logs ORDER BY id DESC LIMIT :n")
    current = pd.read_sql(query, engine, params={"n": WINDOW_SIZE})

    if len(current) < MIN_ROWS:
        print(f"[CHECK] Only {len(current)} rows, need at least {MIN_ROWS}. Skipping.")
        return None

    reference = pd.read_csv(REFERENCE_PATH)
    started = time.perf_counter()
    result = check_drift(reference, current)
    CHECK_DURATION.observe(time.perf_counter() - started)
    CHECKS_TOTAL.inc()
    LAST_CHECK_TS.set(time.time())
    latest_result = result
    update_metrics(result, current)

    drifting = result["dataset_drift"]
    print(f"[CHECK] drift_share={result['drift_share']}, dataset_drift={drifting}")

    now = datetime.now(UTC)

    if drifting and not _was_drifting:
        # A new drift episode started
        cooldown_over = _last_alert_time is None or now - _last_alert_time >= timedelta(
            minutes=ALERT_COOLDOWN_MINUTES
        )
        if cooldown_over:
            drifted = [n for n, f in result["features"].items() if f["drifted"]]
            send_alert(
                "DriftGuard ALERT: data drift detected\n"
                f"Drifted features: {', '.join(drifted)}\n"
                f"Drift share: {result['drift_share'] * 100:.0f}%\n"
                f"Rows checked: {result['n_current']}\n"
                "Consider retraining the model."
            )
            ALERTS_TOTAL.inc()
            _last_alert_time = now
        else:
            print("[CHECK] New drift episode, but cooldown is active. No alert sent.")

    elif not drifting and _was_drifting:
        send_alert("DriftGuard RESOLVED: input data is back to normal.")

    _was_drifting = drifting
    return result


def start_scheduler() -> BackgroundScheduler:
    scheduler = BackgroundScheduler()
    scheduler.add_job(
        run_drift_check, "interval", minutes=CHECK_INTERVAL_MINUTES, id="drift_check"
    )
    scheduler.start()
    print(f"[SCHEDULER] Drift check will run every {CHECK_INTERVAL_MINUTES} minute(s).")
    return scheduler
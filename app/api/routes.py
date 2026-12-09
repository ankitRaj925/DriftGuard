import time

import pandas as pd
from fastapi import APIRouter, Depends, Response
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
from sqlalchemy.orm import Session

from app.config import MODEL_VERSION
from app.db.database import get_db
from app.db.models import PredictionLog
from app.models.loader import FEATURES, get_model
from app.monitoring.metrics import PREDICTION_LATENCY, PREDICTIONS_TOTAL
from app.monitoring.scheduler import run_drift_check
from app.schemas import LoanApplication, PredictionResponse
from app.monitoring import scheduler
from app.monitoring.metrics import (
    PREDICTION_LATENCY,
    PREDICTION_PROBABILITY,
    PREDICTIONS_TOTAL,
)

router = APIRouter()


@router.get("/health")
def health():
    return {"status": "ok", "model_version": MODEL_VERSION}


@router.post("/predict", response_model=PredictionResponse)
def predict(application: LoanApplication, db: Session = Depends(get_db)):
    start = time.perf_counter()

    data = application.model_dump()
    X = pd.DataFrame([data])[FEATURES]

    model = get_model()
    prob = float(model.predict_proba(X)[0][1])
    pred = int(prob >= 0.5)

    log = PredictionLog(
        model_version=MODEL_VERSION,
        default_probability=prob,
        prediction=pred,
        **data,
    )
    db.add(log)
    db.commit()

    PREDICTIONS_TOTAL.labels(prediction=str(pred)).inc()
    PREDICTION_PROBABILITY.observe(prob)
    PREDICTION_LATENCY.observe(time.perf_counter() - start)

    return PredictionResponse(
        default_probability=round(prob, 4),
        prediction=pred,
        version=MODEL_VERSION,
    )


@router.post("/drift/check")
def manual_drift_check():
    """For demos: run the drift check now without waiting for the scheduler."""
    result = run_drift_check()
    if result is None:
        return {"status": "not_enough_data"}
    return result


@router.get("/metrics")
def metrics():
    """Prometheus scrapes metrics from here."""
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)

@router.get("/drift/status")
def drift_status():
    """Returns the result of the most recent drift check."""
    if scheduler.latest_result is None:
        return {"status": "no_check_yet"}
    return scheduler.latest_result
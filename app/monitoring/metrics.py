from prometheus_client import Counter, Gauge, Histogram

PREDICTIONS_TOTAL = Counter(
    "driftguard_predictions_total", "Total predictions served", ["prediction"]
)
PREDICTION_LATENCY = Histogram(
    "driftguard_prediction_latency_seconds", "Latency of /predict"
)

DATASET_DRIFT = Gauge("driftguard_dataset_drift", "1 if dataset drifted, else 0")
DRIFT_SHARE = Gauge("driftguard_drift_share", "Share of drifted features (0 to 1)")
FEATURE_PSI = Gauge("driftguard_feature_psi", "PSI per feature", ["feature"])
FEATURE_KS = Gauge("driftguard_feature_ks", "KS statistic per feature", ["feature"])
ALERTS_TOTAL = Counter("driftguard_alerts_total", "Total drift alerts sent")

CHECKS_TOTAL = Counter("driftguard_checks_total", "Total drift checks executed")
CHECK_DURATION = Histogram(
    "driftguard_check_duration_seconds", "Time taken by one drift check"
)
LAST_CHECK_TS = Gauge(
    "driftguard_last_check_timestamp_seconds", "Unix time of the last drift check"
)
WINDOW_ROWS = Gauge("driftguard_window_rows", "Rows in the current monitoring window")
FEATURE_PVALUE = Gauge(
    "driftguard_feature_p_value", "KS-test p-value per feature", ["feature"]
)
FEATURE_MEAN = Gauge(
    "driftguard_feature_mean", "Mean of each feature in the current window", ["feature"]
)
PREDICTION_PROBABILITY = Histogram(
    "driftguard_prediction_probability",
    "Distribution of predicted default probabilities",
    buckets=[0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0],
)
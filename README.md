<p align="center">
  <img src="https://capsule-render.vercel.app/api?type=waving&color=0:042F2E,100:10B981&height=210&section=header&text=DriftGuard&fontSize=64&fontColor=ffffff&fontAlignY=38&desc=Python%20|%20FastAPI%20|%20KS-Test%20%2B%20PSI%20|%20Prometheus%20|%20Grafana&descAlignY=62&descSize=16" width="100%" alt="DriftGuard"/>
</p>

<p align="center">
  <a href="https://github.com/ankitRaj925/DriftGuard">
    <img src="https://readme-typing-svg.demolab.com?font=Fira+Code&weight=600&size=20&duration=3000&pause=1000&color=10B981&center=true&vCenter=true&width=700&lines=Machine+Learning+Model+Monitoring+%26+Drift+Detection;Real-Time+KS+Test+%26+PSI+Drift+Analysis;State-Based+Telegram+Alerting+%26+Grafana+Observability" alt="Typing SVG" />
  </a>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.11-3776AB?style=for-the-badge&logo=python&logoColor=white&labelColor=0F172A" alt="Python 3.11"/>
  <img src="https://img.shields.io/badge/FastAPI-REST_API-009688?style=for-the-badge&logo=fastapi&logoColor=white&labelColor=0F172A" alt="FastAPI"/>
  <img src="https://img.shields.io/badge/PostgreSQL-Logging-4169E1?style=for-the-badge&logo=postgresql&logoColor=white&labelColor=0F172A" alt="PostgreSQL"/>
  <img src="https://img.shields.io/badge/Docker-Compose-2496ED?style=for-the-badge&logo=docker&logoColor=white&labelColor=0F172A" alt="Docker Compose"/>
  <br/>
  <img src="https://img.shields.io/badge/Prometheus-Metrics-E6522C?style=for-the-badge&logo=prometheus&logoColor=white&labelColor=0F172A" alt="Prometheus"/>
  <img src="https://img.shields.io/badge/Grafana-Dashboards-F46800?style=for-the-badge&logo=grafana&logoColor=white&labelColor=0F172A" alt="Grafana"/>
  <img src="https://img.shields.io/badge/scikit--learn-ML_Model-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white&labelColor=0F172A" alt="scikit-learn"/>
  <a href="https://github.com/ankitRaj925/DriftGuard/actions">
    <img src="https://img.shields.io/github/actions/workflow/status/ankitRaj925/DriftGuard/ci.yml?branch=main&style=for-the-badge&logo=githubactions&logoColor=white&label=CI&labelColor=0F172A" alt="CI Status"/>
  </a>
</p>

> *"The engine light for machine learning models in production — catch data drift before predictions degrade silently."*

**A production-ready ML monitoring and data drift detection service built with FastAPI, PostgreSQL, Prometheus, and Grafana.** It serves a loan-default model, logs every live prediction, runs scheduled Kolmogorov-Smirnov (KS) and Population Stability Index (PSI) checks against the training baseline, and sends state-based Telegram alerts when input distributions shift.

🔗 **API Docs:** `http://localhost:8000/docs` · **Grafana:** `http://localhost:3000` · *run with one `docker compose up` command below* ⬇️

---

## 🧭 Table of Contents
- [🎯 Overview](#-overview)
- [🧰 Tech Stack](#-tech-stack)
- [🧩 Architecture](#-architecture)
- [🔬 How Drift Detection Works](#-how-drift-detection-works)
- [🚨 Alerting](#-alerting)
- [📸 Screenshots](#-screenshots)
- [🚀 Quick Start](#-quick-start)
- [🔧 Configuration](#-configuration)
- [🔌 API and Metrics](#-api-and-metrics)
- [🧪 Testing and CI](#-testing-and-ci)
- [📁 Project Structure](#-project-structure)
- [🚧 Limitations and Roadmap](#-limitations-and-roadmap)

---

## 🎯 Overview

A model that works on launch day quietly gets worse as the real world changes. This is called data drift, and most teams notice it only after the damage is done.

DriftGuard serves a loan-default model, stores every prediction, and keeps checking whether recent inputs still look like the data the model was trained on. When they stop matching, the team gets an alert.

Example: a bank trains a loan model on older applicants. When incomes and loan sizes shift, its decisions degrade silently. DriftGuard flags that shift early so the team can retrain.

**What it does**
- Detects drift with the KS test and PSI on a sliding window of recent predictions
- Sends a Telegram message when drift starts and another when it resolves
- Exposes Prometheus metrics and a ready-made Grafana dashboard
- Runs as a single `docker compose up`

---

## 🧰 Tech Stack

<p align="center">
  <img src="https://img.shields.io/badge/Python_3.11-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python"/>
  <img src="https://img.shields.io/badge/FastAPI-009688?style=for-the-badge&logo=fastapi&logoColor=white" alt="FastAPI"/>
  <img src="https://img.shields.io/badge/PostgreSQL-4169E1?style=for-the-badge&logo=postgresql&logoColor=white" alt="PostgreSQL"/>
  <img src="https://img.shields.io/badge/Docker-2496ED?style=for-the-badge&logo=docker&logoColor=white" alt="Docker"/>
  <img src="https://img.shields.io/badge/Prometheus-E6522C?style=for-the-badge&logo=prometheus&logoColor=white" alt="Prometheus"/>
  <img src="https://img.shields.io/badge/Grafana-F46800?style=for-the-badge&logo=grafana&logoColor=white" alt="Grafana"/>
  <br/>
  <img src="https://img.shields.io/badge/scikit--learn-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white" alt="scikit-learn"/>
  <img src="https://img.shields.io/badge/Pandas-150458?style=for-the-badge&logo=pandas&logoColor=white" alt="Pandas"/>
  <img src="https://img.shields.io/badge/NumPy-013243?style=for-the-badge&logo=numpy&logoColor=white" alt="NumPy"/>
  <img src="https://img.shields.io/badge/SciPy-8CAAE6?style=for-the-badge&logo=scipy&logoColor=white" alt="SciPy"/>
  <img src="https://img.shields.io/badge/Pytest-0A9EDC?style=for-the-badge&logo=pytest&logoColor=white" alt="Pytest"/>
  <img src="https://img.shields.io/badge/GitHub_Actions-2088FF?style=for-the-badge&logo=githubactions&logoColor=white" alt="GitHub Actions"/>
</p>

<details>
<summary><b>Technology details</b></summary>
<br/>

| Technology | Role in DriftGuard |
| :--- | :--- |
| **Python 3.11** | Core language for the API, training and monitoring |
| **FastAPI** | Serves `/predict`, `/health`, `/metrics` and drift endpoints, with Pydantic request validation |
| **PostgreSQL** | Stores every prediction (inputs, output, timestamp, model version) |
| **Docker / Compose** | Runs app, database, Prometheus and Grafana together |
| **Prometheus** | Scrapes the app's `/metrics` every 5 seconds |
| **Grafana** | Dashboard provisioned automatically from `dashboards/driftguard.json` |
| **scikit-learn** | Random Forest demo model trained on German Credit data |
| **pandas** | Loads the monitoring window and reference data |
| **NumPy** | Quantile bins and histograms for PSI |
| **SciPy** | Two-sample Kolmogorov-Smirnov test |
| **GitHub Actions** | CI: lint with Ruff, then run the test suite |
| **pytest** | 10 tests for drift logic and the API |

Also used: SQLAlchemy (ORM), APScheduler (periodic checks), Telegram Bot API (alerts), Ruff (linting), SQLite (isolated test database).

</details>

---

## 🧩 Architecture

```mermaid
%%{init: {'theme':'base','themeVariables':{'fontFamily':'Segoe UI, Arial, sans-serif','primaryColor':'#111827','primaryTextColor':'#E5E7EB','primaryBorderColor':'#10B981','lineColor':'#64748B','tertiaryColor':'#0B1220'}}}%%
flowchart LR
    SIM["Traffic simulator<br/>normal + drifted"]:::muted

    subgraph SERVE["Serving"]
        API["POST /predict<br/>validate, score, log"]:::core
        MODEL["Random Forest"]:::core
        METRICS["GET /metrics"]:::core
    end

    subgraph DATA["Data"]
        DB[("PostgreSQL<br/>prediction_logs")]:::muted
        REF[("reference.csv<br/>training baseline")]:::muted
    end

    subgraph MON["Monitoring"]
        SCHED["Scheduler"]:::core
        DRIFT["Drift engine<br/>KS test + PSI"]:::core
        STATE["Alert state<br/>ALERT, RESOLVED, cooldown"]:::core
    end

    subgraph OBS["Observability"]
        PROM["Prometheus"]:::muted
        GRAF["Grafana"]:::muted
    end

    TG["Telegram"]:::alert

    SIM -->|requests| API
    API --> MODEL
    API -->|log| DB
    SCHED -->|last 200 rows| DB
    SCHED --> DRIFT
    REF -->|baseline| DRIFT
    DRIFT --> STATE
    STATE -->|on state change| TG
    DRIFT -.->|gauges| METRICS
    PROM -->|scrape| METRICS
    GRAF -->|PromQL| PROM

    classDef core fill:#111827,stroke:#10B981,color:#E5E7EB,stroke-width:2px
    classDef muted fill:#111827,stroke:#475569,color:#CBD5E1,stroke-width:1.5px
    classDef alert fill:#1F1315,stroke:#F87171,color:#FECACA,stroke-width:2px

    style SERVE fill:#0B1220,stroke:#1E293B,color:#94A3B8
    style DATA fill:#0B1220,stroke:#1E293B,color:#94A3B8
    style MON fill:#0B1220,stroke:#1E293B,color:#94A3B8
    style OBS fill:#0B1220,stroke:#1E293B,color:#94A3B8
    linkStyle default stroke:#64748B,stroke-width:1.5px
```

Flow: every prediction is logged, the scheduler compares the latest window with the training baseline, results are exposed as metrics for Prometheus and Grafana, and Telegram is notified only when the drift state changes.

---

## 🔬 How Drift Detection Works

For each of the 7 input features, the last 200 predictions are compared with the training data using two complementary checks:

| Check | Question it answers | Drift when |
| :--- | :--- | :--- |
| **KS test** | Are the two distributions statistically different? | `p-value < 0.05` |
| **PSI** | How large is the shift? | `PSI > 0.2` |

A feature is flagged only when both agree. KS alone fires on tiny, harmless shifts in large samples, while PSI measures size. Together they cut false alarms.

The dataset counts as drifted when at least 30% of features drift.

| PSI | Meaning |
| :--- | :--- |
| below `0.1` | stable |
| `0.1` to `0.2` | slight shift |
| above `0.2` | significant shift |

---

## 🚨 Alerting

Alerts are state-based, not periodic, to avoid alert fatigue. One incident produces one `ALERT` and one `RESOLVED`.

```mermaid
%%{init: {'theme':'base','themeVariables':{'fontFamily':'Segoe UI, Arial, sans-serif','primaryColor':'#111827','primaryTextColor':'#E5E7EB','primaryBorderColor':'#10B981','lineColor':'#64748B','tertiaryColor':'#0B1220'}}}%%
stateDiagram-v2
    direction LR
    [*] --> Healthy
    Healthy --> Drifting: drift starts, ALERT sent
    Drifting --> Drifting: drift continues, silent
    Drifting --> Healthy: drift ends, RESOLVED sent
```

A new drift episode inside the cooldown window sends no `ALERT`.

---

## 📸 Screenshots

<table>
  <tr>
    <td align="center" valign="top">
      <img src="docs/images/01-grafana-drift-detected.png" alt="Grafana dashboard in the DRIFT state" width="440"/><br/>
      <sub><b>Drift detected</b> in Grafana</sub>
    </td>
    <td align="center" valign="top">
      <img src="docs/images/02-grafana-recovery.png" alt="Grafana dashboard after recovery" width="440"/><br/>
      <sub><b>Recovery</b> once healthy traffic resumes</sub>
    </td>
  </tr>
  <tr>
    <td align="center" valign="middle">
      <img src="docs/images/05-prometheus-feature-mean.png" alt="credit_amount mean rising during drift" width="440"/><br/>
      <sub><b>Prometheus:</b> mean of <code>credit_amount</code> during a drift run</sub>
    </td>
    <td align="center" valign="middle">
      <img src="docs/images/03-telegram-alerts.jpeg" alt="Telegram ALERT and RESOLVED messages" width="210"/><br/>
      <sub><b>Telegram</b> ALERT and RESOLVED</sub>
    </td>
  </tr>
</table>

<details>
<summary><b>More screenshots: Swagger, Prometheus targets, tests</b></summary>
<br/>
<table>
  <tr>
    <td align="center" valign="top">
      <img src="docs/images/06-swagger-api.png" alt="Swagger UI with all endpoints" width="420"/><br/>
      <sub><b>Swagger UI</b></sub>
    </td>
    <td align="center" valign="top">
      <img src="docs/images/04-prometheus-targets.png" alt="Prometheus targets, all UP" width="420"/><br/>
      <sub><b>Prometheus targets</b></sub>
    </td>
  </tr>
</table>
<p align="center">
  <img src="docs/images/07-pytest-passing.png" alt="10 tests passing" width="640"/><br/>
  <sub><b>Test suite:</b> 10 passed</sub>
</p>
</details>

<details>
<summary><b>All exported metrics in Grafana (Metrics Drilldown)</b></summary>
<br/>
<p align="center">
  <img src="docs/images/08-grafana-all-metrics.png" alt="All driftguard metrics in Grafana Metrics Drilldown" width="720"/>
</p>
</details>

---

## 🚀 Quick Start

Requirements: Docker Desktop, and Python 3.11 (only for the simulator).

```bash
git clone [https://github.com/ankitRaj925/DriftGuard.git](https://github.com/ankitRaj925/DriftGuard.git)
cd DriftGuard
cp .env.example .env        # Windows PowerShell: copy .env.example .env
docker compose up --build -d
```

The model and reference data are trained during the image build, so a fresh clone works out of the box.

| Service | URL | Login |
| :--- | :--- | :--- |
| **API docs** | http://localhost:8000/docs | none |
| **Grafana** | http://localhost:3000 | `admin` / `admin` (local demo only) |
| **Prometheus** | http://localhost:9090 | none |

Run the demo. The simulator samples from the training baseline, so copy it out of the container first:

```bash
mkdir -p data                # Windows PowerShell: New-Item -ItemType Directory -Force data
docker compose cp app:/code/data/reference.csv data/reference.csv
pip install pandas requests

python simulator/simulate.py --mode normal --n 200   # healthy traffic
python simulator/simulate.py --mode drift  --n 200   # shifted inputs
python simulator/simulate.py --mode normal --n 200   # recovery
```

Wait up to one minute after each step for the next drift check, or trigger one instantly with `POST /drift/check`.

<details>
<summary><b>Enable Telegram alerts</b></summary>
<br/>

1. Create a bot with `@BotFather` and copy the token.
2. Open your bot in Telegram, press **Start**, and send any message.
3. Get your chat id from `https://api.telegram.org/bot<TOKEN>/getUpdates`.
4. Put both in `.env`:
   ```env
   TELEGRAM_BOT_TOKEN=your_token
   TELEGRAM_CHAT_ID=your_chat_id
   ```
5. Apply with `docker compose up -d --force-recreate app`.

Without these, alerts are printed to the app logs only. Never commit `.env`.

</details>

---

## 🔧 Configuration

All values come from `.env`. The values below are tuned for a quick demo; production would use larger ones.

| Variable | Demo value | Meaning |
| :--- | :--- | :--- |
| `CHECK_INTERVAL_MINUTES` | `1` | How often drift is checked |
| `WINDOW_SIZE` | `200` | Most recent predictions compared |
| `MIN_ROWS` | `100` | Minimum rows required to run a check |
| `ALERT_COOLDOWN_MINUTES` | `10` | Minimum gap between ALERTs |
| `TELEGRAM_BOT_TOKEN` | empty | Optional |
| `TELEGRAM_CHAT_ID` | empty | Optional |

---

## 🔌 API and Metrics

| Method | Endpoint | Purpose |
| :--- | :--- | :--- |
| `POST` | `/predict` | Returns default probability and logs the prediction |
| `GET` | `/health` | Service and model version |
| `POST` | `/drift/check` | Runs a drift check immediately |
| `GET` | `/drift/status` | Result of the latest check |
| `GET` | `/metrics` | Prometheus metrics |

<details>
<summary><b>Prometheus metrics</b></summary>
<br/>

| Metric | Type | Meaning |
| :--- | :--- | :--- |
| `driftguard_predictions_total` | Counter | Predictions served, by class |
| `driftguard_prediction_latency_seconds` | Histogram | `/predict` latency |
| `driftguard_prediction_probability` | Histogram | Distribution of predicted probabilities |
| `driftguard_dataset_drift` | Gauge | 1 if the dataset is drifting |
| `driftguard_drift_share` | Gauge | Share of drifted features |
| `driftguard_feature_psi` | Gauge | PSI per feature |
| `driftguard_feature_ks` | Gauge | KS statistic per feature |
| `driftguard_feature_p_value` | Gauge | KS p-value per feature |
| `driftguard_feature_mean` | Gauge | Mean of each feature in the window |
| `driftguard_window_rows` | Gauge | Rows in the current window |
| `driftguard_alerts_total` | Counter | Alerts sent |
| `driftguard_checks_total` | Counter | Drift checks executed |
| `driftguard_check_duration_seconds` | Histogram | Time taken by one drift check |
| `driftguard_last_check_timestamp_seconds` | Gauge | Unix time of the last drift check |

</details>

---

## 🧪 Testing and CI

```bash
pip install -r requirements-dev.txt
ruff check .
python -m pytest -v
```

10 tests cover PSI behaviour, drift detection on matching and shifted data, input validation (for example `age = -5` returns `422`), and the metrics endpoint. Tests use a dummy model and a separate SQLite database, so they need no trained model, Postgres or Telegram.

GitHub Actions runs Ruff and pytest on every push and pull request.

---

## 📁 Project Structure

```text
DriftGuard/
├── app/
│   ├── api/routes.py          # /predict, /health, /drift/*, /metrics
│   ├── models/                # training script and model loader
│   ├── db/                    # SQLAlchemy engine and prediction log table
│   ├── monitoring/            # drift.py, scheduler.py, metrics.py
│   ├── alerts/notify.py       # Telegram alerts
│   └── config.py, schemas.py, main.py
├── simulator/simulate.py      # normal and drifted traffic generator
├── prometheus/prometheus.yml
├── grafana/provisioning/      # datasource and dashboard provisioning
├── dashboards/driftguard.json
├── tests/                     # drift logic and API tests
├── .github/workflows/ci.yml
├── Dockerfile
└── docker-compose.yml
```

---

## 🚧 Limitations and Roadmap

**Limitations**
- Drift in the demo is injected by the simulator. It proves the detection and alerting pipeline works, not that it caught natural drift.
- The model is intentionally simple (test AUC about 0.68 on a 1,000-row dataset). The focus is monitoring, not model accuracy.
- Alert state and cooldown live in memory and reset on restart. Production would persist them.
- Only input (data) drift is monitored, not concept drift or accuracy, because ground-truth labels are not available here.
- Demo credentials and open ports are for local use. A deployment needs authentication, private Prometheus and Postgres, and HTTPS.

**Roadmap**
- [ ] Replay a real time-ordered loan dataset to show natural drift
- [ ] MLflow model registry and drift-triggered retraining
- [ ] Chi-square test for low-cardinality features
- [ ] Persist alert state in the database
- [ ] API key authentication

---

## 👤 Author

Built by **[Ankit](https://github.com/ankitRaj925)**  
If this project was useful, consider giving it a ⭐

<p align="center">
  <img src="https://capsule-render.vercel.app/api?type=waving&color=0:042F2E,100:10B981&height=100&section=footer" width="100%" alt="footer wave"/>
</p>
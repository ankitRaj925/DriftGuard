<div align="center">

<img src="https://capsule-render.vercel.app/api?type=slice&color=0:0B1026,50:3B1D8F,100:0E7490&height=250&section=header&text=DriftGuard&fontSize=64&fontColor=F8FAFC&fontAlignY=40&animation=fadeIn&desc=ML%20Model%20Monitoring%20%26%20Drift%20Detection&descAlignY=62&descSize=20&descColor=22D3EE" alt="DriftGuard banner" width="100%"/>

<img src="https://readme-typing-svg.demolab.com?font=Fira+Code&weight=600&size=21&pause=1100&color=22D3EE&center=true&vCenter=true&width=720&lines=Catch+data+drift+before+your+model+fails;KS+test+%2B+PSI+on+a+sliding+window;State-based+Telegram+ALERT+%26+RESOLVED;Live+Prometheus+%2B+Grafana+dashboards;One+command%3A+docker+compose+up" alt="Typing animation" />

<br/>

![Python](https://img.shields.io/badge/Python-3.11-3B1D8F?style=for-the-badge&logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-REST_API-0E7490?style=for-the-badge&logo=fastapi&logoColor=white)
![PostgreSQL](https://img.shields.io/badge/PostgreSQL-Prediction_Logs-3B1D8F?style=for-the-badge&logo=postgresql&logoColor=white)
![Prometheus](https://img.shields.io/badge/Prometheus-Metrics-0E7490?style=for-the-badge&logo=prometheus&logoColor=white)
![Grafana](https://img.shields.io/badge/Grafana-Dashboard-3B1D8F?style=for-the-badge&logo=grafana&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-Compose-0E7490?style=for-the-badge&logo=docker&logoColor=white)

[![CI](https://img.shields.io/github/actions/workflow/status/ankitRaj925/driftguard/ci.yml?branch=main&style=flat-square&label=CI&color=0E7490&labelColor=0B1026)](https://github.com/ankitRaj925/driftguard/actions)
![Tests](https://img.shields.io/badge/tests-10_passing-22D3EE?style=flat-square&labelColor=0B1026)
![Last commit](https://img.shields.io/github/last-commit/ankitRaj925/driftguard?style=flat-square&color=7C3AED&labelColor=0B1026)
![License](https://img.shields.io/badge/license-MIT-FB7185?style=flat-square&labelColor=0B1026)

<br/>

<img src="docs/images/01-grafana-drift-detected.png" alt="DriftGuard Grafana dashboard in the DRIFT state" width="92%"/>

</div>

---

## 📑 Table of Contents

- [🎯 Overview](#-overview)
- [🧰 Tech Stack](#-tech-stack)
- [🏗️ Architecture](#️-architecture)
- [🔬 How Drift Detection Works](#-how-drift-detection-works)
- [🚨 Alerting](#-alerting)
- [📸 Screenshots](#-screenshots)
- [🚀 Quick Start](#-quick-start)
- [🔌 API and Metrics](#-api-and-metrics)
- [⚙️ Configuration](#️-configuration)
- [🧪 Testing and CI](#-testing-and-ci)
- [📁 Project Structure](#-project-structure)
- [⚠️ Limitations and Roadmap](#️-limitations-and-roadmap)

---

## 🎯 Overview

A model that works on launch day quietly degrades as the real world changes. This is **data drift**, and most teams notice it only after the damage is done.

DriftGuard serves a loan-default model, stores every prediction, and keeps checking whether recent inputs still look like the data the model was trained on. When they stop matching, the team gets an alert.

> 🚗 **In plain words:** it is the engine light for your AI model. It warns you before the breakdown, not after.

**Real-world example:** a bank's loan model is trained on older applicants. When incomes and loan sizes shift, its decisions degrade silently. DriftGuard flags the shift early so the team can retrain.

<div align="center">

| 🔁 Detect | 📲 Alert | 📊 Visualize | 📦 Ship |
|:---:|:---:|:---:|:---:|
| KS test + PSI on a sliding window | Telegram on drift start and end | Prometheus + Grafana | One `docker compose up` |

| 7 features monitored | 2 statistical tests | 4 containers | 10 tests |
|:---:|:---:|:---:|:---:|
| numeric loan inputs | KS and PSI combined | app, db, prometheus, grafana | drift logic and API |

</div>

---

## 🧰 Tech Stack

<div align="center">

<img src="https://skillicons.dev/icons?i=py,fastapi,postgres,docker,prometheus,grafana&perline=6" alt="Python, FastAPI, PostgreSQL, Docker, Prometheus, Grafana"/><br/>
<img src="https://skillicons.dev/icons?i=sklearn,pandas,numpy,scipy,githubactions,pytest&perline=6" alt="scikit-learn, pandas, NumPy, SciPy, GitHub Actions, pytest"/>

</div>

<details>
<summary><b>🔎 Technology details (click to expand)</b></summary>

<br/>

| Technology | Role in DriftGuard |
|---|---|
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

**Also used:** SQLAlchemy (ORM), APScheduler (periodic checks), Telegram Bot API (alerts), Ruff (linting), SQLite (isolated test database).

</details>

---

## 🏗️ Architecture

<div align="center">

```mermaid
%%{init: {'theme':'base','themeVariables':{'fontFamily':'Segoe UI, Arial, sans-serif','primaryColor':'#1E1B4B','primaryTextColor':'#F8FAFC','primaryBorderColor':'#22D3EE','lineColor':'#22D3EE','tertiaryColor':'#0B1026'}}}%%
flowchart LR
    SIM["🧪 <b>Traffic Simulator</b><br/>normal + drifted"]:::client

    subgraph SERVE["⚡ Serving layer"]
        direction TB
        API["<b>POST /predict</b><br/>validate · score · log"]:::api
        MODEL["🌲 <b>Random Forest</b><br/>default probability"]:::ml
        METRICS["<b>GET /metrics</b><br/>Prometheus format"]:::api
    end

    subgraph DATA["🗄️ Data layer"]
        direction TB
        DB[("🐘 <b>PostgreSQL</b><br/>prediction_logs")]:::db
        REF[("📁 <b>reference.csv</b><br/>training baseline")]:::db
    end

    subgraph MON["🔬 Monitoring layer"]
        direction TB
        SCHED["⏱️ <b>Scheduler</b><br/>every N minutes"]:::job
        DRIFT["📐 <b>Drift engine</b><br/>KS test + PSI"]:::job
        STATE["🚦 <b>Alert state</b><br/>ALERT · RESOLVED · cooldown"]:::job
    end

    subgraph OBS["📊 Observability"]
        direction TB
        PROM["📈 <b>Prometheus</b><br/>scrape every 5s"]:::obs
        GRAF["🖥️ <b>Grafana</b><br/>live dashboard"]:::obs
    end

    TG["📲 <b>Telegram</b><br/>ALERT / RESOLVED"]:::alert

    SIM -->|HTTP requests| API
    API --> MODEL
    API -->|log every prediction| DB
    SCHED -->|last 200 rows| DB
    SCHED --> DRIFT
    REF -->|baseline| DRIFT
    DRIFT --> STATE
    STATE -->|on state change| TG
    DRIFT -.->|drift gauges| METRICS
    PROM -->|scrape| METRICS
    GRAF -->|PromQL| PROM

    classDef client fill:#0B1026,stroke:#94A3B8,color:#E2E8F0,stroke-width:2px
    classDef api fill:#3B1D8F,stroke:#A78BFA,color:#F5F3FF,stroke-width:2px
    classDef ml fill:#14532D,stroke:#4ADE80,color:#F0FDF4,stroke-width:2px
    classDef db fill:#1E3A8A,stroke:#60A5FA,color:#EFF6FF,stroke-width:2px
    classDef job fill:#0E7490,stroke:#22D3EE,color:#ECFEFF,stroke-width:2px
    classDef obs fill:#78350F,stroke:#FBBF24,color:#FFFBEB,stroke-width:2px
    classDef alert fill:#881337,stroke:#FB7185,color:#FFF1F2,stroke-width:2px

    style SERVE fill:#1E1B4B,stroke:#7C3AED,stroke-width:2px,color:#DDD6FE
    style DATA fill:#0F1B3D,stroke:#3B82F6,stroke-width:2px,color:#BFDBFE
    style MON fill:#0A2E3B,stroke:#22D3EE,stroke-width:2px,color:#A5F3FC
    style OBS fill:#2B1A07,stroke:#F59E0B,stroke-width:2px,color:#FDE68A
    linkStyle default stroke:#22D3EE,stroke-width:2px
```

</div>

**Flow:** each prediction is logged, the scheduler compares the latest window with the training baseline, results are exposed as metrics for Prometheus and Grafana, and Telegram is notified only when the drift state changes.

---

## 🔬 How Drift Detection Works

For each of the 7 input features, the last **200 predictions** are compared with the **training data** using two complementary checks:

| Check | Question it answers | Drift when |
|---|---|---|
| **KS test** | Are the two distributions statistically different? | p-value < 0.05 |
| **PSI** | How large is the shift? | PSI > 0.2 |

A feature is flagged only when **both** agree. KS alone fires on tiny, harmless shifts in large samples, while PSI measures size. Together they cut false alarms.

The **dataset** counts as drifted when at least **30%** of features drift.

| PSI | Meaning |
|---|---|
| below 0.1 | 🟢 stable |
| 0.1 to 0.2 | 🟡 slight shift |
| above 0.2 | 🔴 significant shift |

---

## 🚨 Alerting

Alerts are **state-based**, not periodic, to avoid alert fatigue. One incident produces one ALERT and one RESOLVED.

<div align="center">

```mermaid
%%{init: {'theme':'base','themeVariables':{'fontFamily':'Segoe UI, Arial, sans-serif','primaryColor':'#0E7490','primaryTextColor':'#F8FAFC','primaryBorderColor':'#22D3EE','lineColor':'#22D3EE','secondaryColor':'#881337','tertiaryColor':'#0B1026'}}}%%
stateDiagram-v2
    direction LR
    [*] --> Healthy
    Healthy --> Drifting: drift starts<br/>🔴 ALERT (if cooldown is over)
    Drifting --> Drifting: drift continues<br/>silent
    Drifting --> Healthy: drift ends<br/>🟢 RESOLVED
```

</div>

A new drift episode inside the **cooldown window** sends no ALERT.

---

## 📸 Screenshots

<div align="center">

### 🔴 Drift detected

<img src="docs/images/01-grafana-drift-detected.png" alt="Grafana dashboard showing the DRIFT state" width="880"/>

### ✅ Recovery

<img src="docs/images/02-grafana-recovery.png" alt="PSI and drift share falling back to normal after healthy traffic resumes" width="880"/>

<sub>Once healthy traffic resumes, PSI falls and drift share drops from 43% back to 0%. The badge returns to NO DRIFT and a RESOLVED message is sent.</sub>

### 📲 Telegram alerts

<img src="docs/images/03-telegram-alerts.jpeg" alt="Telegram ALERT and RESOLVED messages" width="340"/>

### 📡 Prometheus

| Targets | Feature mean during drift |
|:---:|:---:|
| <img src="docs/images/04-prometheus-targets.png" alt="Prometheus targets UP" width="440"/> | <img src="docs/images/05-prometheus-feature-mean.png" alt="credit_amount mean rising during drift" width="440"/> |

### 🧪 API and tests

| Swagger UI | Test suite |
|:---:|:---:|
| <img src="docs/images/06-swagger-api.png" alt="Swagger endpoints" width="440"/> | <img src="docs/images/07-pytest-passing.png" alt="10 tests passing" width="440"/> |

</div>

<details>
<summary><b>📊 All exported metrics (Grafana Metrics Drilldown)</b></summary>

<br/>

<img src="docs/images/08-grafana-all-metrics.png" alt="All driftguard metrics in Grafana Metrics Drilldown" width="100%"/>

</details>

---

## 🚀 Quick Start

**Requirements:** Docker Desktop, and Python 3.11 (only for the simulator).

```bash
git clone https://github.com/ankitRaj925/driftguard.git
cd driftguard
cp .env.example .env        # optionally add Telegram token and chat id
docker compose up --build -d
```

The model and reference data are trained during the image build, so a fresh clone works out of the box.

| Service | URL | Login |
|---|---|---|
| 📖 API docs | http://localhost:8000/docs | none |
| 🖥️ Grafana | http://localhost:3000 | `admin` / `admin` (local demo only) |
| 📈 Prometheus | http://localhost:9090 | none |

**Run the demo:**

```bash
pip install pandas requests
python simulator/simulate.py --mode normal --n 200   # healthy traffic
python simulator/simulate.py --mode drift  --n 200   # shifted inputs
python simulator/simulate.py --mode normal --n 200   # recovery
```

Wait up to one minute after each step for the next drift check, or trigger one instantly with `POST /drift/check`.

<details>
<summary><b>📲 Enable Telegram alerts</b></summary>

<br/>

1. Create a bot with **@BotFather** and copy the token.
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

## 🔌 API and Metrics

| Method | Endpoint | Purpose |
|---|---|---|
| `POST` | `/predict` | Returns default probability and logs the prediction |
| `GET` | `/health` | Service and model version |
| `POST` | `/drift/check` | Runs a drift check immediately |
| `GET` | `/drift/status` | Result of the latest check |
| `GET` | `/metrics` | Prometheus metrics |

<details>
<summary><b>📡 Prometheus metrics</b></summary>

<br/>

| Metric | Type | Meaning |
|---|---|---|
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

## ⚙️ Configuration

All values come from `.env`. The values below are tuned for a quick demo; production would use larger ones.

| Variable | Demo value | Meaning |
|---|---|---|
| `CHECK_INTERVAL_MINUTES` | `1` | How often drift is checked |
| `WINDOW_SIZE` | `200` | Most recent predictions compared |
| `MIN_ROWS` | `100` | Minimum rows required to run a check |
| `ALERT_COOLDOWN_MINUTES` | `10` | Minimum gap between ALERTs |
| `TELEGRAM_BOT_TOKEN` | empty | Optional |
| `TELEGRAM_CHAT_ID` | empty | Optional |

---

## 🧪 Testing and CI

```bash
pip install -r requirements-dev.txt
ruff check .
python -m pytest -v
```

10 tests cover PSI behaviour, drift detection on matching and shifted data, input validation (for example `age = -5` returns 422), and the metrics endpoint. Tests use a dummy model and a separate SQLite database, so they need no trained model, Postgres or Telegram.

GitHub Actions runs Ruff and pytest on every push and pull request.

---

## 📁 Project Structure

```
driftguard/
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

## ⚠️ Limitations and Roadmap

**Honest limitations**

- Drift in the demo is **injected by the simulator**, so it proves the detection and alerting pipeline works, not that it caught natural drift.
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

**Ankit** · [@ankitRaj925](https://github.com/ankitRaj925)

An independent project exploring MLOps: model serving, drift monitoring and observability.

<div align="center">

If this project was useful or interesting, consider giving it a ⭐

<img src="https://capsule-render.vercel.app/api?type=slice&color=0:0E7490,50:3B1D8F,100:0B1026&height=110&section=footer" alt="footer" width="100%"/>

</div>
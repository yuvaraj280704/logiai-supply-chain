# LogiAI – AI-Powered Shipment Delivery Risk Prediction and Management System

**LogiAI** is an enterprise-grade supply chain intelligence web application built with Python, Streamlit, and Scikit-learn. It predicts logistics shipment delivery risks, identifies potential delivery delays, flags SLA breaches before they occur, and delivers dynamic, intelligent operational recommendations.

Designed to mimic modern enterprise control towers, LogiAI combines an executive dashboard aesthetic with real machine learning pipelines—operating completely locally with zero external API or database dependencies.

---

## 🚀 Key Features

- **Executive Supply Chain Dashboard:**
  - Dark navy sidebar (`#14294B`), light background (`#F5F7FC`), and clean card surfaces.
  - 5 Dynamic KPI Summary Cards: Total Shipments, High Risk (8–10), Medium Risk (4–7), Low Risk (1–3), and Predicted SLA Breaches.
  - Interactive Plotly Visualizations: Risk Distribution Doughnut Chart, 7-Day SLA Trend Line Chart, and Top Delay Factor Horizontal Bar Chart.
  - Live Shipment Monitoring Table with multi-facet filters, search, pagination, and inline inspect action.
  - Selected Shipment Detail Card featuring route journey visualizer, delay probability, and AI operational recommendations.

- **Role-Based User Authentication & Login Portal:**
  - Secure CSV-based credential authentication (`data/users.csv`) with salted SHA-256 cryptographic hashing.
  - Demo 1-click accounts for fast evaluation:
    - **Admin:** `admin` / `admin` (Role: Supply Chain Ops Director)
    - **Dispatcher:** `dispatcher` / `dispatch123` (Role: Chief Dispatch Officer)
    - **Analyst:** `analyst` / `analyst123` (Role: Risk & Compliance Analyst)
  - Self-service operator registration tab to onboard new team members.
  - Profile card in sidebar with user initials, role, and one-click Sign Out.

- **Multi-Model Machine Learning Engine (Zero Target Leakage):**
  1. **Shipment Risk Classifier (Random Forest):** Classifies shipments into *Low Risk*, *Medium Risk*, *High Risk*, and *Critical Risk*.
  2. **Shipment Risk Regressor (Random Forest):** Predicts calibrated continuous risk scores between 1 and 10 ($R^2 = 0.925$, $\text{MAE} = 0.48$).
  3. **SLA Breach Predictor (Random Forest):** Predicts likelihood of SLA violation along with confidence probabilities.
  4. **AI Mitigation Asset Recommender (Random Forest - 97.9% Accuracy):** Trained on historical disruption profiles to prescribe concrete operational solutions: **Alternative Routes, Alternative Planes/Flights, Alternative Maritime Ports, and Intermodal Rail Modal Shifts**.

- **Interactive & Batch CSV AI Risk & Solution Engine:**
  - **Batch CSV Analysis:** Upload any shipment CSV file or analyze the active dataset to predict risk scores, identify SLA breaches, and generate concrete, empirical operational solutions for every at-risk shipment.
  - **Data-Driven Prescriptive Solutions:** Solutions are formulated by benchmarking active disruptions against the 1,200 trained historical shipment cohort.
  - **Solution Deliverables:** Root cause diagnosis, Tier 1/Tier 2 routing interventions, projected post-solution risk reduction (e.g. dropping score from 8/10 to 3/10), estimated time recovery, and ready-to-dispatch customer SLA exception notices.
  - **Export Capability:** One-click download of full risk predictions and AI solutions report as CSV.

- **Intelligent Recommendation Engine:**
  - Dynamically synthesizes proactive operational mitigation strategies based on active disruption triggers (e.g., severe storms, port terminal bottlenecks, flight re-bookings, off-peak highway rerouting, emergency contingency routes).

- **Data Management & Audit Logging:**
  - 100% flat-file CSV architecture (`data/sample_shipments.csv` and `data/prediction_history.csv`).
  - Upload custom CSV datasets, inspect schemas, audit missing values, and review summary statistics.
  - Export filtered shipment risk reports and SLA audit logs as CSV.

---

## 🛠️ Technology Stack

| Layer | Technology |
|---|---|
| **Frontend UI** | Streamlit, Custom CSS, Plotly Express & Graph Objects, HTML5 |
| **Backend & Logic** | Python 3.10+, Pandas, NumPy |
| **Machine Learning** | Scikit-learn (RandomForestClassifier, RandomForestRegressor, ColumnTransformer, Pipelines) |
| **Model Persistence** | Joblib (`.pkl`) |
| **Data Storage** | Local CSV flat-files |

---

## 📂 Project Directory Structure

```text
LogiAI/
├── app.py                     # Streamlit application main entry point
├── requirements.txt           # Project dependencies
├── README.md                  # System documentation
│
├── data/
│   ├── sample_shipments.csv   # 1,200 benchmark multi-modal shipment records
│   └── prediction_history.csv # Persistent live prediction log
│
├── models/
│   ├── risk_classifier.pkl    # Serialized Random Forest classifier
│   ├── risk_score_regressor.pkl# Serialized Random Forest regressor
│   ├── sla_predictor.pkl      # Serialized SLA breach predictor
│   └── model_metrics.json     # Saved evaluation metrics & confusion matrices
│
├── modules/
│   ├── data_loader.py         # CSV loader, dataset generator & schema validator
│   ├── preprocessing.py       # Scikit-learn ColumnTransformer pipelines
│   ├── model_training.py      # Multi-model training and evaluation harness
│   ├── risk_prediction.py     # Inference engine for risk scoring & breakdown
│   ├── sla_prediction.py      # SLA breach classifier & delay estimator
│   ├── recommendation_engine.py# Dynamic domain recommendation logic
│   ├── dashboard.py           # Page 1: Main executive dashboard
│   ├── shipment_page.py       # Page 2: Shipment directory & AI prediction form
│   ├── alerts_page.py         # Page 3: Active risk alerts & exceptions
│   ├── analytics.py           # Page 4: Deep-dive network analytics
│   ├── reports_page.py        # Page 5: Report generation & CSV downloads
│   ├── data_sources_page.py   # Page 6: CSV schema & data source management
│   ├── model_page.py          # Page 7: Model performance & retraining suite
│   └── settings_page.py       # Page 8: Application settings & audit reset
│
├── utils/
│   ├── config.py              # Configuration constants, paths & color themes
│   ├── helper.py              # Badge formatting, KPIs & utility routines
│   └── styling.py             # Custom CSS injection & card components
│
└── assets/
    └── logo.png               # LogiAI brand logo
```

---

## ⚡ Installation & Quickstart

### 1. Prerequisites
Ensure Python 3.10+ is installed on your system.

### 2. Install Dependencies
```bash
pip install -r requirements.txt
```

### 3. Run the Application
```bash
python run.py
```
*(Alternatively, you can also run directly with `streamlit run app.py`)*

The application will launch in your browser at `http://localhost:8501`.

---

## 📊 Pages & Capabilities

1. **📊 Dashboard:** Full executive control tower with summary KPIs, risk doughnut, SLA 7-day trend, top delay factor bar chart, shipment monitoring table, and selected shipment detail panel with AI recommendations.
2. **📦 Shipments:** Complete searchable and filterable directory, an interactive single shipment AI predictor form, and registry addition tool.
3. **⚠️ Risk Alerts:** Triage queue categorizing shipments by Critical (Red), High (Orange), Medium (Yellow), and SLA Breach status with direct operational guidance.
4. **📈 Analytics:** Multi-dimensional charts covering transport mode spread, weather impact, traffic congestion curves, distance vs transit days, and multi-factor radar footprints.
5. **📑 Reports:** Export custom filtered risk reports, SLA breach audits, and prediction logs as CSV.
6. **🗄️ Data Sources:** Ingest custom CSV datasets, inspect schemas, analyze null values, view statistics, or re-synthesize benchmark datasets.
7. **🧠 Model Performance:** Live evaluation metrics (Accuracy, Precision, Recall, F1, Confusion Matrices, MAE, RMSE, R²) with one-click model retraining.
8. **⚙️ Settings:** Architecture specifications, 1-10 risk classification standards, and audit history purge.

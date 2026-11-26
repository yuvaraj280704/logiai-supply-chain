# LogiAI – AI-Powered Shipment Delivery Risk Prediction and Management System

**LogiAI** is an enterprise-grade supply chain intelligence web application built with Python, Streamlit, SQLite, and Scikit-learn. It predicts logistics shipment delivery risks, identifies potential delivery delays, flags SLA breaches before they occur, manages multi-modal fleet assets and commercial drivers, and provides smart dispatch recommendations.

**Primary Storage Architecture:** LogiAI uses **SQLite (`database/logiai.db`)** as its primary, permanent local storage engine. All operational data—including shipments, vehicles, drivers, deliveries, maintenance records, and AI prediction histories—are permanently stored locally on your system. Furthermore, **the AI models train and retrain directly from verified historical records stored in the SQLite database**.

---

## 🚀 Key Features & Capabilities

### 1. Primary SQLite Local Storage (`database/logiai.db`)
- **Physical Local File:** Stored at `database/logiai.db` inside your project directory.
- **Relational Integrity:** Fully relational database enforcing Foreign Key constraints (`PRAGMA foreign_keys = ON`), transactions (`BEGIN / COMMIT / ROLLBACK`), and Write-Ahead Logging (`WAL`).
- **10 Core Tables:**
  1. `shipments` – Multi-modal shipment telemetry, deadlines, priority, and verified delivery outcomes.
  2. `vehicles` – Commercial fleet registry (Trucks, Vans, Aircraft, Rail, Marine) with mileage and service windows.
  3. `drivers` – Professional commercial drivers, license credentials, and availability.
  4. `driver_deliveries` – Ground-truth delivery logs, actual timestamps, on-time status, and distance traveled.
  5. `vehicle_maintenance` – Workshop service records, maintenance costs, and service schedules.
  6. `vehicle_breakdown_predictions` – Sensor diagnostics (engine temp, battery health, tire wear) and breakdown probabilities.
  7. `shipment_assignments` – Confirmed smart dispatch pairings connecting shipments with optimal vehicles and drivers.
  8. `shipment_priority_history` – Audit trail of all priority adjustments (Critical, High, Medium, Low).
  9. `ai_prediction_history` – Real-time AI risk and SLA predictions logged at registration.
  10. `ai_training_history` – Supervised model training metrics, versions, and verified dataset source attribution.

### 2. AI Training Directly from SQLite
- **Direct Database Ingestion:** AI models retrieve training datasets directly from `database/logiai.db` via SQL queries.
- **Ground-Truth Supervision:** Supervised models train strictly on verified historical records (`is_verified_outcome = 1` with actual delivery days and SLA outcomes). Predictions are never used as training labels.
- **5 Supervised Machine Learning Models:**
  1. **Shipment Risk Classifier (Random Forest):** Classifies shipments into *Low Risk*, *Medium Risk*, *High Risk*, and *Critical Risk*.
  2. **Shipment Risk Regressor (Random Forest):** Predicts calibrated continuous risk scores between 1 and 10 ($R^2 > 0.92$, $\text{MAE} < 0.49$).
  3. **SLA Breach Predictor (Random Forest):** Predicts binary likelihood of SLA delay with confidence probabilities.
  4. **AI Mitigation Asset Recommender (Random Forest - 97.9% Accuracy):** Prescribes concrete rerouting interventions: **Alternative Routes, Alternative Flights, Alternative Ports, or Intermodal Rail Shifts**.
  5. **Vehicle Breakdown Predictor (Random Forest Classifier):** Evaluates vehicle sensor telemetry to forecast mechanical breakdown probabilities before dispatch.
- **Model Promotion Guard:** Evaluates candidate models against active production models before promoting to avoid performance regression.

### 3. Commercial Fleet & Telematics Management
- Maintain multi-modal vehicle inventory (Heavy Trucks, Medium Vans, Cargo Aircraft, Intermodal Rail, Container Vessels).
- Track odometer mileage, maintenance history, and service schedules.
- Real-time overdue maintenance alerts.

### 4. Driver Performance & Delivery Scorecards
- Roster of commercial drivers with license validation and live availability.
- Empirical driver ranking based on actual verified delivery logs stored in SQLite (On-Time Delivery %, Delayed Count, Total Trips).
- Assign drivers to vehicles and tracks active duty status.

### 5. Smart Shipment Assignment & Dispatch
- AI-assisted matching engine that analyzes shipment priority, payload requirements, vehicle capacities, mechanical conditions, and driver performance.
- Computes compatibility match score.
- **Human-in-the-Loop:** Requires explicit user confirmation before recording the dispatch in SQLite and updating vehicle/driver availability.

### 6. Shipment Priority Allocation
- Multi-attribute priority classification: **Critical**, **High**, **Medium**, **Low**.
- Automated AI suggestion based on cargo category (e.g. Cold Chain Pharma, High-Tech), urgency deadline, and risk score.
- Full priority adjustment audit trail in SQLite.

### 7. Database Administration & Backup
- Create non-destructive physical backups (`backups/logiai_backup_YYYYMMDD_HHMMSS.db`) without locking active users.
- Point-in-time restore from any backup snapshot.
- Single-click CSV export for any SQLite table.
- Interactive table record browser with full-text search.

---

## 🛠️ Technology Stack

| Layer | Technology |
|---|---|
| **Primary Database** | SQLite 3 (`database/logiai.db`), WAL mode, Foreign Keys |
| **Frontend UI** | Streamlit, Plotly Express & Graph Objects, Custom CSS |
| **Backend & Ingestion** | Python 3.10+, Pandas, NumPy |
| **Machine Learning** | Scikit-learn (RandomForestClassifier, RandomForestRegressor, ColumnTransformer, Pipelines) |
| **Model Persistence** | Joblib (`.pkl`), JSON metadata |
| **Backup Storage** | Local physical `.db` snapshots in `backups/` |

---

## 📂 Project Directory Structure

```text
LogiAI/
├── app.py                             # Main Streamlit web application & routing
├── run.py                             # Command-line runner script
├── requirements.txt                   # Project Python dependencies
├── README.md                          # Comprehensive documentation
├── Procfile                           # Cloud hosting deployment descriptor
│
├── database/
│   ├── logiai.db                      # PRIMARY PHYSICAL SQLITE DATABASE
│   ├── db_connection.py               # SQLite connection manager & thread safety
│   ├── db_schema.py                   # DDL schemas & indexes for all 10 tables
│   ├── db_operations.py               # Parameterized CRUD operations & metrics
│   ├── train_models_from_database.py  # Direct SQLite ML training & evaluation
│   └── database_manager.py            # Ecosystem orchestration, backups & seeding
│
├── models/
│   ├── risk_classifier.pkl            # Trained Random Forest risk classifier
│   ├── risk_score_regressor.pkl       # Trained Random Forest risk regressor
│   ├── sla_predictor.pkl              # Trained Random Forest SLA predictor
│   ├── solution_recommender.pkl       # Trained AI mitigation recommender
│   ├── vehicle_breakdown_model.pkl    # Trained Vehicle breakdown classifier
│   ├── model_metrics.json             # Model metrics, confusion matrices, labels
│   └── model_metadata.json            # Version tracking & model paths
│
├── modules/
│   ├── dashboard.py                   # Executive dashboard with direct SQLite KPIs
│   ├── shipment_page.py               # Shipment directory & database registration
│   ├── shipment_priority.py           # Priority allocation & audit history
│   ├── fleet_management.py            # Fleet inventory & maintenance logs
│   ├── driver_management.py           # Driver registry & delivery outcome logging
│   ├── driver_performance.py          # Driver scorecard & ranking engine
│   ├── smart_assignment.py            # Smart dispatch asset matching engine
│   ├── vehicle_breakdown_prediction.py# Vehicle sensor telemetry breakdown AI
│   ├── ai_training_management.py      # AI training, retraining & performance page
│   ├── database_management_page.py    # Database backup, restore & table inspection
│   ├── alerts_page.py                 # Risk analysis & AI prescriptive solutions
│   ├── analytics.py                   # Network disruption analytics
│   ├── reports_page.py                # Operational reports & exports
│   └── settings_page.py               # System parameters
│
├── data/
│   ├── sample_shipments.csv           # Initial benchmark dataset
│   ├── prediction_history.csv         # Legacy prediction log fallback
│   └── users.csv                      # User authentication accounts
│
├── backups/                           # Physical SQLite point-in-time backup files
└── utils/
    ├── config.py                      # Global paths, theme palette, and options
    ├── helper.py                      # KPI formatting & risk categorization
    └── styling.py                     # Custom CSS themes
```

---

## 🏃 How to Run the Project

### 1. Prerequisites
Ensure you have Python 3.10 or higher installed.

### 2. Install Dependencies
```powershell
pip install -r requirements.txt
```

### 3. Launch the Application
Start the Streamlit application:
```powershell
streamlit run app.py
```
*(Or alternatively run `python run.py`)*

Open your browser at:
👉 **`http://localhost:8501`**

---

## 🔑 Demo Login Accounts

| Role | Username | Password | Access Level |
|---|---|---|---|
| **Operations Director** | `admin` | `admin` | Full System & Database Access |
| **Chief Dispatcher** | `dispatcher` | `dispatch123` | Dispatch & Fleet Management |
| **Risk Analyst** | `analyst` | `analyst123` | Analytics, Reports & Models |

---

## 🔄 AI Retraining & Data Workflow

```text
               NEW SHIPMENT CREATION
                        │
                        ▼
          Save Shipment in logiai.db
                        │
                        ▼
         Predict Risk & SLA Breach via AI
                        │
                        ▼
         Store Prediction in logiai.db
                        │
                        ▼
         PHYSICAL DELIVERY COMPLETED
                        │
                        ▼
      Record Actual Outcome (Days & SLA Status)
                        │
                        ▼
     Shipment Flagged as is_verified_outcome = 1
                        │
                        ▼
             AI MODEL RETRAINING
        (AI Model Training & Management Page)
                        │
                        ▼
        Retrieve Verified Records from SQLite
                        │
                        ▼
       Train & Evaluate Candidate Models
                        │
                        ▼
      Passes Evaluation Guard -> Promoted to Active
                        │
                        ▼
      Logged in ai_training_history in SQLite
```

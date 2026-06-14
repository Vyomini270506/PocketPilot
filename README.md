# PocketPilot 🚀 | Modular ML Personal Finance Pipeline

PocketPilot is a production-grade, end-to-end Machine Learning backend pipeline built entirely in modular Python scripts. The system tracks user spending habits, groups users into distinct behavioral consumer personas via unsupervised learning, flags mid-month overspending trajectories using early-warning binary risk classification, and dynamically outputs optimized budget allocations.

Targeting highly scalable ML/Software engineering principles, this repository completely replaces unstructured Jupyter notebooks with self-contained, importable scripts managed by a central execution orchestrator.

---

## 📂 Project Architecture & Topology

```text
PocketPilot/
│
├── data/
│   ├── raw/                 # Synthesized raw user datasets (Proportional spending structures)
│   └── processed/           # Feature-engineered variables & clustered tracking metrics
│
├── models/                  # Trained production serialization artifacts (.pkl)
│   ├── cluster_scaler.pkl
│   ├── expense_regressor.pkl
│   ├── overspend_classifier.pkl
│   └── user_clusters.pkl
│
├── src/                     # Core Functional Backend Codebase
│   ├── main.py              # Pipeline Master Orchestrator
│   ├── generate_data.py     # Balanced Synthetic Financial Data Generator
│   ├── preprocess.py        # Feature Engineering Matrix Engine
│   ├── train_expense_model.py # Random Forest Regressor for Trend Forecasting
│   ├── cluster_users.py     # K-Means Behavioral Persona Modeler
│   ├── overspend_predictor.py # Data-Leakage protected Early-Warning Classifier
│   └── budget_engine.py     # Deterministic Heuristic Optimization Logic 
│
├── .gitignore               # Strict exclusion matrix preventing model/data leaks to GitHub
└── README.md                # Technical documentation

🛠️ Production Machine Learning PipelineStage 1: Data Synthesis (generate_data.py)Generates structural profiles across multiple months for two fundamental user classes: earning and non_earning personas. To maintain strict domain alignment, budget constraints scale proportionally with baseline income caps, ensuring realistic financial deficit-to-surplus patterns.Stage 2: Feature Engineering (preprocess.py)Transforms primitive ledger columns into high-signal feature vectors used across down-stream model training matrices:burn_rate: $\frac{\text{Total Spend}}{\text{Total Income}}$ defining systemic financial cash depletion momentum.essential_ratio: Percentage of expenditure dedicated strictly to survival overhead (Rent + Bills + Food).savings_slack: Measure of positive or negative variance against targeted goals.Stage 3: Expenditure Forecasting (train_expense_model.py)Trains a multi-threaded Random Forest Regressor (n_jobs=-1) utilizing temporal Lag Features (shifting chronologically via .groupby("user_id")['total_spend'].shift(1)) to predict upcoming monthly financial overhead based on retrospective behavioral footprints.Stage 4: Unsupervised Behavioral Segmentation (cluster_users.py)Applies Standard Scaling over distance matrices and leverages K-Means Clustering to segment users into 3 highly distinct financial behavioral personas:Cluster 0 (Paycheck-to-Paycheck): Low absolute income brackets running a high critical burn rate ($\approx 1.0$) with tight essential spending ratios ($>70\%$).Cluster 1 & 2 (Wealth Builders & Mid-Career Pros): Highly sustainable, optimized spenders locking away up to $26\%$ of incoming revenue straight into savings allocations.Stage 5: Early-Warning Risk Alerting (overspend_predictor.py)A binary Logistic Regression Classifier configured as a mid-month (Day 15) risk detector.Engineering Insight: Initial iteration resulted in an artificial $100\%$ accuracy due to Data Leakage (the model added total monthly variable columns back to income). To fix this, we simulated real-world mid-month data boundaries (blinding the model to Day 15-30 activity).Final Model Performance: Reached an optimized $85\%$ Prediction Accuracy with an elite $0.94$ Recall Rate, guaranteeing the engine catches $94\%$ of high-risk users before they hit a critical threshold.Stage 6: Optimization Budget Engine (budget_engine.py)A deterministic rule matrix engine that cross-references user cluster identities, matches their risk profiles against the classification warnings, and balances resource equations down to the single ₹ (Rupee).🚀 Execution & VerificationTo run the entire pipeline end-to-end, trigger the unified orchestrator script from the root project directory:Bashpython src/main.py
Expected Sample Pipeline Output Pipeline Run:Plaintext==================================================
🚀 POCKETPILOT: END-TO-END ML PIPELINE EXECUTOR
==================================================

📦 [STAGE 1/6]: Generating Synthetic Financial Datasets...
🔄 Fresh, realistic raw data generated successfully!

🧹 [STAGE 2/6]: Launching Preprocessing Pipeline...
✅ Preprocessing complete! Processed file saved to: data/processed/user_finance_processed.csv

📈 [STAGE 3/6]: Training Expense Forecasting Regressor...
📊 Model Performance Metrics:
🔹 Root Mean Squared Error (RMSE): ₹234.12
🔹 R-squared Score (R²): 0.9412

🤖 [STAGE 4/6]: Running K-Means Behavioral Persona Engine...
🔍 Analyzing Generated Financial Personas:
            income  total_spend  burn_rate  essential_ratio
cluster_id                                                 
0          3085.93      3080.53       1.00             0.72
1         80661.04     59556.54       0.74             0.78
2         50322.28     37069.73       0.74             0.78

⏳ [STAGE 5/6]: Training Risk Classification Matrix...
📊 Classifier Performance Metrics (No Leakage):
🔹 Prediction Accuracy: 0.8467

🎯 [STAGE 6/6]: Querying Personalization Budget Engine...
🎯 [User ID: 142] Financial Audit Matrix
🔹 Profile Archetype: Cluster 0
🔹 Verified Income: ₹3742
🔹 End-of-Month Overspend Alert Flag: 1

📋 Optimized Monthly Budget Boundaries Allocations:
 🔸 Savings Target: ₹75
 🔸 Rent Limit: ₹0
 🔸 Bills Limit: ₹823
 🔸 Grocery Limit: ₹1198
 🔸 Food Limit: ₹823
 🔸 Shopping Limit: ₹299
 🔸 Travel Limit: ₹337
 🔸 Misc Limit: ₹187

==================================================
🎉 PIPELINE EXECUTION SUCCESSFUL IN 1.84 SECONDS!
==================================================





to understand this project: https://gemini.google.com/share/f047f8cc5d0a
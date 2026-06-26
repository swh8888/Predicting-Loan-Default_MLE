"""Central configuration for the ML pipeline.

All paths resolve relative to the project root so the code runs identically
on a local machine and inside the Airflow container, regardless of the current
working directory. The project root is computed from this file's location:
utils/config.py -> parent of utils/ is the project root.

In Docker the repo is mounted at /opt/airflow, so PROJECT_ROOT resolves to
/opt/airflow and every data path lands under the mounted volumes.
"""

import os

# Project root = parent directory of the utils/ folder that holds this file.
# Can be overridden with the PROJECT_ROOT environment variable if ever needed.
PROJECT_ROOT = os.environ.get(
    "PROJECT_ROOT",
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
)

# Top level data locations
DATA_DIR = os.path.join(PROJECT_ROOT, "data")
DATAMART_DIR = os.path.join(PROJECT_ROOT, "datamart")
MODEL_STORE_DIR = os.path.join(PROJECT_ROOT, "model_store")

# Medallion layer directories
BRONZE_DIR = os.path.join(DATAMART_DIR, "bronze")
SILVER_DIR = os.path.join(DATAMART_DIR, "silver")
GOLD_DIR = os.path.join(DATAMART_DIR, "gold")

# Gold sub stores
GOLD_LABEL_STORE_DIR = os.path.join(GOLD_DIR, "label_store")
GOLD_FEATURE_ENGAGEMENT_DIR = os.path.join(GOLD_DIR, "feature_store", "eng")
GOLD_FEATURE_RISK_DIR = os.path.join(GOLD_DIR, "feature_store", "cust_fin_risk")
GOLD_PREDICTIONS_DIR = os.path.join(GOLD_DIR, "predictions")
GOLD_MONITORING_DIR = os.path.join(GOLD_DIR, "monitoring")
GOLD_MODEL_EVAL_DIR = os.path.join(GOLD_DIR, "model_evaluation")
MONITORING_PLOTS_DIR = os.path.join(GOLD_MONITORING_DIR, "plots")

# Source CSV files
SOURCE_FILES = {
    "lms": os.path.join(DATA_DIR, "lms_loan_daily.csv"),
    "clks": os.path.join(DATA_DIR, "feature_clickstream.csv"),
    "attr": os.path.join(DATA_DIR, "features_attributes.csv"),
    "fin": os.path.join(DATA_DIR, "features_financials.csv"),
}

# Time windows
# Full span of monthly snapshots present in the source data.
DATA_START = "2023-01-01"
DATA_END = "2024-12-01"

# Label definition: a loan defaults if it is 30+ days past due at month-on-book 6.
LABEL_DPD = 30
LABEL_MOB = 6

# A feature snapshot at month T is matched to the label observed at month T+6,
# because the loan only reaches mob 6 (its labelling point) six months later.
# This avoids temporal leakage: the label uses future repayment behaviour.
LABEL_LAG_MONTHS = LABEL_MOB

# Training feature months. Start at 2023-07 so the engagement features (which
# look back 6 months) have a full history from 2023-01.
TRAIN_FEATURE_START = "2023-07-01"
TRAIN_FEATURE_END = "2023-12-01"

# Time based split within the training window (prevents train/test contamination).
TRAIN_SPLIT_MONTHS = ["2023-07-01", "2023-08-01", "2023-09-01", "2023-10-01"]
TEST_SPLIT_MONTHS = ["2023-11-01", "2023-12-01"]

# Inference feature months. Labels for 2024-01..2024-06 mature within the data
# window (by 2024-12), so AUC can be computed for those months; later months
# only support stability (PSI) monitoring until their labels mature.
INFERENCE_FEATURE_START = "2024-01-01"
INFERENCE_FEATURE_END = "2024-12-01"

# Modelling
RANDOM_STATE = 42
SCORE_THRESHOLD = 0.5

# PSI drift thresholds
PSI_STABLE = 0.10
PSI_WARN = 0.20

# Feature column groups used by the model
ENGAGEMENT_FEATURES = [f"click_{i}m" for i in range(1, 7)]
RISK_FEATURES = [
    "Credit_History_Age",
    "Num_Fin_Pdts",
    "EMI_to_Salary",
    "Debt_to_Salary",
    "Repayment_Ability",
    "Loans_per_Credit_Item",
    "Loan_Extent",
    "Outstanding_Debt",
    "Interest_Rate",
    "Delay_from_due_date",
    "Changed_Credit_Limit",
]
MODEL_FEATURES = ENGAGEMENT_FEATURES + RISK_FEATURES

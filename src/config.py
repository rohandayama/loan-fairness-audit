"""Paths, data source, sample filters, and feature lists."""

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
RESULTS_DIR = ROOT / "results"
MODELS_DIR = ROOT / "models"

SEED = 42

# HMDA Loan/Application Register via the FFIEC Data Browser API (public, no key).
STATE = "MD"
YEAR = 2023
# 1 = loan originated, 2 = approved but not accepted, 3 = denied.
# Withdrawn/incomplete files (4, 5) and preapproval requests (7, 8) never got
# an approve/deny decision, so they're excluded.
ACTIONS = "1,2,3"
HMDA_URL = ("https://ffiec.cfpb.gov/v2/data-browser-api/view/csv"
            f"?states={STATE}&years={YEAR}&actions_taken={ACTIONS}")
RAW_FILE = RAW_DIR / f"hmda_{YEAR}_{STATE.lower()}.csv"
CLEAN_FILE = PROCESSED_DIR / "hmda_clean.parquet"

# Train / validation / test shares (stratified on the outcome).
SPLIT = {"train": 0.6, "val": 0.2, "test": 0.2}

TARGET = "approved"

# Protected attributes: used ONLY to audit the models, never as inputs.
PROTECTED = ["race", "ethnicity", "sex", "age_group", "age_62_plus"]

# Model inputs, grouped so the proxy analysis can drop a whole group at once.
NUMERIC_FEATURES = [
    "loan_amount", "loan_to_value_ratio", "property_value", "income",
    "debt_to_income", "loan_term",
]
CATEGORICAL_FEATURES = [
    "loan_type", "occupancy_type", "total_units", "conforming_loan_limit",
    "submission_of_application", "applicant_credit_score_type",
    "has_coapplicant", "interest_only_payment",
]
LENDER_FEATURES = ["lender"]
LOCATION_FEATURES = [
    "county", "tract_minority_population_percent",
    "tract_to_msa_income_percentage", "ffiec_msa_md_median_family_income",
    "tract_population", "tract_owner_occupied_units",
    "tract_one_to_four_family_homes", "tract_median_age_of_housing_units",
]
LOCATION_CATEGORICAL = ["county"]
TOP_LENDERS = 50  # lenders outside the top 50 by volume are grouped as "other"

# Columns dropped on purpose because they leak the outcome: they're only
# filled in for approved loans, or set to "not applicable" for denials.
LEAKY_COLUMNS = [
    "interest_rate", "rate_spread", "hoepa_status", "total_loan_costs",
    "total_points_and_fees", "origination_charges", "discount_points",
    "lender_credits", "purchaser_type", "initially_payable_to_institution",
    "preapproval", "aus-1", "aus-2", "aus-3", "aus-4", "aus-5",
    "denial_reason-1", "denial_reason-2", "denial_reason-3", "denial_reason-4",
]

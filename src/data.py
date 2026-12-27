"""Download HMDA data, clean it, and split it into train/val/test.

Sample: Maryland 2023 home-purchase, first-lien, closed-end mortgages on
single-family site-built homes, for personal (non-business) use, where the
lender either approved or denied the application.
"""

import numpy as np
import pandas as pd
import requests
from sklearn.model_selection import train_test_split

from src import config


def download_hmda(force: bool = False) -> None:
    """Download the state/year LAR extract from the FFIEC Data Browser API."""
    if config.RAW_FILE.exists() and not force:
        print(f"HMDA file already downloaded: {config.RAW_FILE.name}")
        return
    config.RAW_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Downloading HMDA {config.YEAR} {config.STATE}...")
    # The API answers with a redirect to a cached CSV; requests follows it.
    with requests.get(config.HMDA_URL, stream=True, timeout=600) as resp:
        resp.raise_for_status()
        with open(config.RAW_FILE, "wb") as f:
            for chunk in resp.iter_content(chunk_size=1 << 20):
                f.write(chunk)
    print(f"Saved {config.RAW_FILE.stat().st_size / 1e6:.0f} MB to {config.RAW_FILE}")


# ---------------------------------------------------------------------------
# Cleaning helpers
# ---------------------------------------------------------------------------

# HMDA reports DTI as ranges outside 36-49%, and as exact values inside it.
# Ranges are mapped to their midpoint so the column can be used as a number.
DTI_MAP = {"<20%": 15, "20%-<30%": 25, "30%-<36%": 33, "50%-60%": 55, ">60%": 65}

RACE_MAP = {
    "White": "White",
    "Black or African American": "Black",
    "Asian": "Asian",
    "American Indian or Alaska Native": "Other minority",
    "Native Hawaiian or Other Pacific Islander": "Other minority",
    "2 or more minority races": "Other minority",
    "Joint": "Joint",
}
ETHNICITY_MAP = {"Hispanic or Latino": "Hispanic",
                 "Not Hispanic or Latino": "Not Hispanic", "Joint": "Joint"}
SEX_MAP = {"Male": "Male", "Female": "Female", "Joint": "Joint"}
AGE_MAP = {"<25": "<25", "25-34": "25-34", "35-44": "35-44", "45-54": "45-54",
           "55-64": "55-64", "65-74": "65-74", ">74": "75+"}


def _to_num(s: pd.Series) -> pd.Series:
    """Numeric conversion; HMDA's 'Exempt', 'NA', and blank become NaN."""
    return pd.to_numeric(s, errors="coerce")


def _filter_sample(df: pd.DataFrame) -> pd.DataFrame:
    keep = (
        (df["loan_purpose"] == 1)                       # home purchase
        & (df["lien_status"] == 1)                      # first lien
        & (df["open-end_line_of_credit"] == 2)          # closed-end
        & (df["reverse_mortgage"] == 2)
        & (df["business_or_commercial_purpose"] == 2)
        & (df["derived_dwelling_category"] == "Single Family (1-4 Units):Site-Built")
    )
    return df.loc[keep]


def _protected(df: pd.DataFrame) -> pd.DataFrame:
    """Audit-only columns. Anything unreported becomes 'Not available'."""
    na = "Not available"
    age = df["applicant_age"].astype(str).map(AGE_MAP).fillna(na)
    above62 = df["applicant_age_above_62"].map({"Yes": "62+", "No": "Under 62"}).fillna(na)
    return pd.DataFrame({
        "race": df["derived_race"].map(RACE_MAP).fillna(na),
        "ethnicity": df["derived_ethnicity"].map(ETHNICITY_MAP).fillna(na),
        "sex": df["derived_sex"].map(SEX_MAP).fillna(na),
        "age_group": age,
        "age_62_plus": above62,
    }, index=df.index)


def _features(df: pd.DataFrame) -> pd.DataFrame:
    """Model inputs. Protected attributes and leaky columns are never built here."""
    dti = df["debt_to_income_ratio"].astype(str)
    out = pd.DataFrame(index=df.index)

    out["loan_amount"] = _to_num(df["loan_amount"])
    out["loan_to_value_ratio"] = _to_num(df["loan_to_value_ratio"])
    out["property_value"] = _to_num(df["property_value"])
    out["income"] = _to_num(df["income"])  # thousands of dollars
    out["debt_to_income"] = dti.map(DTI_MAP).fillna(_to_num(dti))
    out["loan_term"] = _to_num(df["loan_term"])

    out["loan_type"] = df["loan_type"].astype(str)
    out["occupancy_type"] = df["occupancy_type"].astype(str)
    out["total_units"] = df["total_units"].astype(str)
    out["conforming_loan_limit"] = df["conforming_loan_limit"].astype(str)
    out["submission_of_application"] = df["submission_of_application"].astype(str)
    out["applicant_credit_score_type"] = df["applicant_credit_score_type"].astype(str)
    # Co-applicant credit score type 10 means "no co-applicant".
    out["has_coapplicant"] = (df["co-applicant_credit_score_type"] != 10).astype(int).astype(str)
    out["interest_only_payment"] = df["interest_only_payment"].astype(str)

    top = df["lei"].value_counts().head(config.TOP_LENDERS).index
    out["lender"] = df["lei"].where(df["lei"].isin(top), "other")

    out["county"] = df["county_code"].astype("Int64").astype(str)
    for c in config.LOCATION_FEATURES:
        if c != "county":
            out[c] = _to_num(df[c])

    # Lender-reported values above these are almost always typos (LTV of
    # 1,000%+, $1B homes) and would dominate the logistic regression.
    out["loan_to_value_ratio"] = out["loan_to_value_ratio"].where(out["loan_to_value_ratio"] <= 200)
    out["income"] = out["income"].where(out["income"].abs() <= 10_000)
    return out


def add_split(df: pd.DataFrame) -> pd.DataFrame:
    """Stratified 60/20/20 train/val/test split with a fixed seed."""
    idx = np.arange(len(df))
    y = df[config.TARGET].values
    train, rest = train_test_split(idx, train_size=config.SPLIT["train"],
                                   stratify=y, random_state=config.SEED)
    val_share = config.SPLIT["val"] / (config.SPLIT["val"] + config.SPLIT["test"])
    val, test = train_test_split(rest, train_size=val_share, stratify=y[rest],
                                 random_state=config.SEED)
    split = np.empty(len(df), dtype=object)
    split[train], split[val], split[test] = "train", "val", "test"
    return df.assign(split=split)


def load_clean(rebuild: bool = False) -> pd.DataFrame:
    """Return the cleaned table (features + protected + target + split)."""
    if config.CLEAN_FILE.exists() and not rebuild:
        return pd.read_parquet(config.CLEAN_FILE)

    raw = pd.read_csv(config.RAW_FILE, low_memory=False)
    sample = _filter_sample(raw)
    clean = pd.concat([
        _features(sample),
        _protected(sample),
        pd.DataFrame({config.TARGET: sample["action_taken"].isin([1, 2]).astype(int)},
                     index=sample.index),
    ], axis=1).reset_index(drop=True)
    clean = add_split(clean)

    config.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    clean.to_parquet(config.CLEAN_FILE, index=False)

    print(f"HMDA: {len(raw):,} approved/denied applications -> {len(sample):,} in sample "
          f"(home purchase, first lien, single-family, non-business)")
    print(f"Approval rate: {clean[config.TARGET].mean():.1%}")
    print("Split sizes:", clean["split"].value_counts().to_dict())
    return clean


def feature_columns(include_location: bool = True, include_lender: bool = True) -> list[str]:
    cols = config.NUMERIC_FEATURES + config.CATEGORICAL_FEATURES
    if include_lender:
        cols += config.LENDER_FEATURES
    if include_location:
        cols += config.LOCATION_FEATURES
    return cols

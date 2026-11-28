"""
Preprocessing pipeline for the Customer Personality Analysis dataset.

Usage (from the project root):
    python -m src.preprocessing

Outputs:
    data/processed/clean_data.csv        -> cleaned + engineered features (human readable, with ID)
    data/processed/model_ready.csv       -> log-transformed + scaled features (feed this to the algorithms)
    data/processed/preprocessing_log.txt -> what was removed / changed
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

RAW_PATH = Path("data/raw/marketing_campaign.csv")
OUT_DIR = Path("data/processed")

# ------------------------------------------------------------------ config
MNT_COLS = ["MntWines", "MntFruits", "MntMeatProducts",
            "MntFishProducts", "MntSweetProducts", "MntGoldProds"]
CMP_COLS = ["AcceptedCmp1", "AcceptedCmp2", "AcceptedCmp3",
            "AcceptedCmp4", "AcceptedCmp5", "Response"]
CONSTANT_COLS = ["Z_CostContact", "Z_Revenue"]

MAX_AGE = 100             # birth years like 1893 / 1899 / 1900 are data-entry errors
INCOME_UPPER = 200_000    # 666,666 is an obvious outlier (next highest is ~162k)
EDU_ORDER = {"Basic": 0, "Graduation": 1, "2n Cycle": 2, "Master": 2, "PhD": 3}

# Features used for clustering (final model-ready matrix)
CLUSTER_FEATURES = [
    "Age", "Income", "Education_Level", "Living_With_Partner", "Total_Children",
    "Recency", "Customer_Tenure_Days",
    "Total_Spent", "Total_Purchases",
    "NumDealsPurchases", "NumWebVisitsMonth",
    "Total_Accepted_Cmp",
]
# Right-skewed columns -> log1p before scaling.
# (Checked: Income and Total_Purchases are only mildly skewed (~0.3) and log made them worse.)
LOG_COLS = ["Total_Spent", "NumDealsPurchases"]


# ------------------------------------------------------------------ steps
def load_raw(path=RAW_PATH) -> pd.DataFrame:
    # NOTE: this file is TAB separated
    return pd.read_csv(path, sep="\t")


def clean(df: pd.DataFrame, log: list) -> pd.DataFrame:
    df = df.copy()
    n0 = len(df)

    # 1. drop constant columns (no information)
    df = df.drop(columns=CONSTANT_COLS)
    log.append(f"Dropped constant columns: {CONSTANT_COLS}")

    # 2. duplicates (ignoring ID: same customer registered under different IDs)
    subset = df.columns.drop("ID")
    n = df.duplicated(subset=subset).sum()
    df = df.drop_duplicates(subset=subset).reset_index(drop=True)
    log.append(f"Removed {n} duplicate rows (identical on every column except ID)")

    # 3. dates
    df["Dt_Customer"] = pd.to_datetime(df["Dt_Customer"], format="%d-%m-%Y")

    # 4. Marital status: fix / remove invalid categories
    bad = df["Marital_Status"].isin(["Absurd", "YOLO"])
    log.append(f"Removed {bad.sum()} rows with invalid Marital_Status (Absurd/YOLO)")
    df = df[~bad].copy()
    df["Marital_Status"] = df["Marital_Status"].replace({"Alone": "Single"})

    # 5. Age (reference year = last registration year in the data -> reproducible)
    ref_year = df["Dt_Customer"].dt.year.max()
    df["Age"] = ref_year - df["Year_Birth"]
    bad = df["Age"] > MAX_AGE
    log.append(f"Removed {bad.sum()} rows with Age > {MAX_AGE} (impossible birth years)")
    df = df[~bad].copy()

    # 6. Income outliers
    bad = df["Income"] > INCOME_UPPER
    log.append(f"Removed {bad.sum()} rows with Income > {INCOME_UPPER:,}")
    df = df[~bad].copy()

    # 7. Income missing values -> median of the same education level
    n_missing = int(df["Income"].isna().sum())
    df["Income"] = df["Income"].fillna(df.groupby("Education")["Income"].transform("median"))
    log.append(f"Imputed {n_missing} missing Income values (median per Education level)")

    log.append(f"Rows after cleaning: {n0} -> {len(df)}")
    return df.reset_index(drop=True)


def engineer(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    ref_date = df["Dt_Customer"].max()

    df["Customer_Tenure_Days"] = (ref_date - df["Dt_Customer"]).dt.days
    df["Total_Children"] = df["Kidhome"] + df["Teenhome"]
    df["Is_Parent"] = (df["Total_Children"] > 0).astype(int)
    df["Living_With_Partner"] = df["Marital_Status"].isin(["Married", "Together"]).astype(int)
    df["Family_Size"] = df["Living_With_Partner"] + 1 + df["Total_Children"]
    df["Education_Level"] = df["Education"].map(EDU_ORDER)

    df["Total_Spent"] = df[MNT_COLS].sum(axis=1)
    df["Total_Purchases"] = (df["NumWebPurchases"] + df["NumCatalogPurchases"]
                             + df["NumStorePurchases"])
    df["Total_Accepted_Cmp"] = df[CMP_COLS].sum(axis=1)

    # customers with no purchase at all carry no behavioural signal
    return df[df["Total_Purchases"] > 0].reset_index(drop=True)


def make_model_ready(df: pd.DataFrame):
    X = df[CLUSTER_FEATURES].copy()
    for c in LOG_COLS:
        X[c] = np.log1p(X[c])
    scaler = StandardScaler()
    X_scaled = pd.DataFrame(scaler.fit_transform(X), columns=CLUSTER_FEATURES, index=df.index)
    return X_scaled, scaler


def run(raw_path=RAW_PATH, out_dir=OUT_DIR):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    log = []

    raw = load_raw(raw_path)
    log.append(f"Raw shape: {raw.shape}")
    df = clean(raw, log)
    n_before = len(df)
    df = engineer(df)
    log.append(f"Removed {n_before - len(df)} rows with zero purchases")
    log.append(f"Final shape (clean_data): {df.shape}")

    X_scaled, _ = make_model_ready(df)
    assert X_scaled.isna().sum().sum() == 0, "NaNs left in model-ready data"
    log.append(f"Final shape (model_ready): {X_scaled.shape}")

    df.to_csv(out_dir / "clean_data.csv", index=False)
    X_scaled.to_csv(out_dir / "model_ready.csv", index=False)
    (out_dir / "preprocessing_log.txt").write_text("\n".join(log), encoding="utf-8")
    print("\n".join(log))
    return df, X_scaled


if __name__ == "__main__":
    run()

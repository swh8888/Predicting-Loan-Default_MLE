"""Helpers to assemble the modelling dataset from the gold feature stores.

The gold tables are written by Spark as parquet directories; pandas/pyarrow
reads those directories directly. Keeping the ML stages in pandas avoids
running a second Spark session alongside the Airflow scheduler.

Leakage control: a feature snapshot at month T is joined to the label observed
at month T+6 (LABEL_LAG_MONTHS), because the loan only reaches its labelling
point (mob 6) six months after the feature snapshot. Features therefore never
see future repayment behaviour.
"""

import os

import pandas as pd

from utils import config
from utils.date_utils import add_months


def _read_partition(directory, prefix, date_str):
    """Read a single gold parquet partition into a pandas DataFrame.

    Returns None if the partition does not exist (some months legitimately have
    no data, e.g. early engagement months without 6 months of history).
    """
    path = os.path.join(directory, f"{prefix}_{date_str.replace('-', '_')}.parquet")
    if not os.path.exists(path):
        return None
    return pd.read_parquet(path)


def load_features_for_month(date_str):
    """Load and join engagement + financial risk features for one feature month.

    The financial/loan application population is the base: a customer must have
    financial data to be scored at application time. Clickstream engagement is
    supplementary, so we LEFT join it onto the risk table. Customers with no
    clickstream history keep null click features, which the model's imputer
    handles. (Some cohorts, e.g. new customers from mid-2024 onward, have no
    clickstream at all; an inner join would silently drop them entirely.)

    Returns a DataFrame keyed by Customer_ID with all MODEL_FEATURES columns and
    a feature_month column, or None if the risk feature store is missing.
    """
    risk = _read_partition(config.GOLD_FEATURE_RISK_DIR, "gold_ft_store_cust_fin_risk", date_str)
    if risk is None:
        return None
    risk = risk.drop(columns=["snapshot_date"], errors="ignore")

    engag = _read_partition(config.GOLD_FEATURE_ENGAGEMENT_DIR, "gold_ft_store_engagement", date_str)
    if engag is not None:
        engag = engag.drop(columns=["snapshot_date"], errors="ignore")
        merged = risk.merge(engag, on="Customer_ID", how="left")
    else:
        merged = risk
    merged["feature_month"] = date_str

    # Guarantee every expected feature column exists
    for c in config.MODEL_FEATURES:
        if c not in merged.columns:
            merged[c] = pd.NA
    return merged


def load_labels_for_label_month(label_month):
    """Load the label store for a label month, deduplicated to one row per customer.

    A customer may hold multiple loans; we take the max label so any defaulting
    loan marks the customer as default for that cohort.
    """
    labels = _read_partition(config.GOLD_LABEL_STORE_DIR, "gold_label_store", label_month)
    if labels is None:
        return None
    labels = labels.groupby("Customer_ID", as_index=False)["label"].max()
    return labels


def build_labelled_dataset(feature_months):
    """Build a labelled modelling table across the given feature months.

    For each feature month T, features at T are joined to labels observed at
    T + LABEL_LAG_MONTHS. Months whose label is not yet available are skipped.

    Returns a single concatenated DataFrame with MODEL_FEATURES, 'label',
    'Customer_ID' and 'feature_month'.
    """
    frames = []
    for t in feature_months:
        feats = load_features_for_month(t)
        if feats is None or feats.empty:
            print(f"[feature_store] no features for {t}, skipping")
            continue
        label_month = add_months(t, config.LABEL_LAG_MONTHS)
        labels = load_labels_for_label_month(label_month)
        if labels is None or labels.empty:
            print(f"[feature_store] no matured labels at {label_month} for feature month {t}, skipping")
            continue
        joined = feats.merge(labels, on="Customer_ID", how="inner")
        print(f"[feature_store] feature month {t} -> label month {label_month}: {len(joined)} rows")
        frames.append(joined)

    if not frames:
        raise RuntimeError("No labelled rows could be built. Check the gold tables and date windows.")
    return pd.concat(frames, ignore_index=True)

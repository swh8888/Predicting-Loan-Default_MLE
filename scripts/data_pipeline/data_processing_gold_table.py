"""Gold layer: label store and feature stores.

Adapted from Sample Assignment 2 (Tan Yin Yun). Produces three tables per
snapshot month:
  - label store: default label (30dpd at mob 6) per loan
  - engagement feature store: last 6 months of clickstream activity
  - customer financial risk feature store: engineered credit-risk features
"""

import os
from datetime import datetime

from dateutil.relativedelta import relativedelta
import pyspark.sql.functions as F
from pyspark.sql.functions import col
from pyspark.sql.types import StringType, IntegerType

from utils import config


def process_labels_gold_table(snapshot_date_str, spark, dpd=None, mob=None):
    """Build the label store for one month.

    A loan is labelled 1 (default) when its days-past-due reaches dpd at
    month-on-book mob, else 0. Defaults come from config (30dpd at mob 6).
    """
    dpd = config.LABEL_DPD if dpd is None else dpd
    mob = config.LABEL_MOB if mob is None else mob

    silver_dir = os.path.join(config.SILVER_DIR, "lms")
    os.makedirs(config.GOLD_LABEL_STORE_DIR, exist_ok=True)

    partition = f"silver_loan_daily_{snapshot_date_str.replace('-', '_')}.parquet"
    filepath = os.path.join(silver_dir, partition)
    df = spark.read.parquet(filepath)
    print(f"[gold:label] loaded {filepath} row count: {df.count()}")

    df = df.filter(col("mob") == mob)
    df = df.withColumn("label", F.when(col("dpd") >= dpd, 1).otherwise(0).cast(IntegerType()))
    df = df.withColumn("label_def", F.lit(f"{dpd}dpd_{mob}mob").cast(StringType()))
    df = df.select("loan_id", "Customer_ID", "label", "label_def", "snapshot_date")

    out = os.path.join(config.GOLD_LABEL_STORE_DIR, f"gold_label_store_{snapshot_date_str.replace('-', '_')}.parquet")
    df.write.mode("overwrite").parquet(out)
    print(f"[gold:label] saved to: {out}")
    return df


def process_fts_gold_engag_table(snapshot_date_str, spark):
    """Build the engagement feature store: clicks from each of the last 6 months.

    Reads the previous 6 monthly silver clickstream partitions and pivots
    fe_1 into click_1m..click_6m. Months without data become null columns,
    which is expected for the earliest snapshots that lack 6 months of history.
    """
    silver_dir = os.path.join(config.SILVER_DIR, "clks")
    os.makedirs(config.GOLD_FEATURE_ENGAGEMENT_DIR, exist_ok=True)

    snapshot_date = datetime.strptime(snapshot_date_str, "%Y-%m-%d")
    all_dfs = []
    for i in range(1, 7):
        month_date = snapshot_date - relativedelta(months=i)
        partition = f"silver_clks_mthly_{month_date.strftime('%Y_%m_%d')}.parquet"
        filepath = os.path.join(silver_dir, partition)
        if not os.path.exists(filepath):
            print(f"[gold:engag] no data {i} months ago ({filepath})")
            continue
        df = spark.read.parquet(filepath)
        df = df.select("Customer_ID", "fe_1").withColumn("months_ago", F.lit(i))
        all_dfs.append(df)

    if not all_dfs:
        print("[gold:engag] no history for any of the previous 6 months, skipping")
        return None

    union_df = all_dfs[0]
    for df in all_dfs[1:]:
        union_df = union_df.unionByName(df)

    pivot_df = (
        union_df.groupBy("Customer_ID")
        .pivot("months_ago", [1, 2, 3, 4, 5, 6])
        .agg(F.first("fe_1"))
    )
    for i in range(1, 7):
        if str(i) in pivot_df.columns:
            pivot_df = pivot_df.withColumnRenamed(str(i), f"click_{i}m")
        else:
            pivot_df = pivot_df.withColumn(f"click_{i}m", F.lit(None).cast("int"))

    pivot_df = pivot_df.withColumn("snapshot_date", F.lit(snapshot_date_str))
    ordered = ["Customer_ID", "snapshot_date"] + [f"click_{i}m" for i in range(1, 7)]
    df_final = pivot_df.select(ordered)

    out = os.path.join(config.GOLD_FEATURE_ENGAGEMENT_DIR, f"gold_ft_store_engagement_{snapshot_date_str.replace('-', '_')}.parquet")
    df_final.write.mode("overwrite").parquet(out)
    print(f"[gold:engag] saved to: {out}")
    return df_final


def process_fts_gold_cust_risk_table(snapshot_date_str, spark):
    """Build the customer financial risk feature store for one month."""
    silver_dir = os.path.join(config.SILVER_DIR, "fin")
    os.makedirs(config.GOLD_FEATURE_RISK_DIR, exist_ok=True)

    partition = f"silver_fin_mthly_{snapshot_date_str.replace('-', '_')}.parquet"
    filepath = os.path.join(silver_dir, partition)
    df = spark.read.parquet(filepath)
    print(f"[gold:risk] loaded {filepath} row count: {df.count()}")

    df = df.select(
        "Customer_ID", "snapshot_date", "Credit_History_Age", "Num_Fin_Pdts",
        "EMI_to_Salary", "Debt_to_Salary", "Repayment_Ability",
        "Loans_per_Credit_Item", "Loan_Extent", "Outstanding_Debt",
        "Interest_Rate", "Delay_from_due_date", "Changed_Credit_Limit",
    )

    out = os.path.join(config.GOLD_FEATURE_RISK_DIR, f"gold_ft_store_cust_fin_risk_{snapshot_date_str.replace('-', '_')}.parquet")
    df.write.mode("overwrite").parquet(out)
    print(f"[gold:risk] saved to: {out}")
    return df


def run(snapshot_date_str, spark):
    """Build all gold tables for a single snapshot month."""
    process_labels_gold_table(snapshot_date_str, spark)
    process_fts_gold_engag_table(snapshot_date_str, spark)
    process_fts_gold_cust_risk_table(snapshot_date_str, spark)

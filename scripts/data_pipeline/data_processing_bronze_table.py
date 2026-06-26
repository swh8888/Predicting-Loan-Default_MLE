"""Bronze layer: raw ingestion of the four source CSVs, partitioned by month.

Each source is filtered to a single snapshot date and written as a CSV partition
under datamart/bronze/<source>/. Logic is adapted from the Sample Assignment 2
data pipeline (Tan Yin Yun) and parameterised through utils.config so it runs
unchanged locally and inside the Airflow container.
"""

import os
from datetime import datetime

from pyspark.sql.functions import col

from utils import config


def _ingest(snapshot_date_str, source_key, out_subdir, prefix, spark):
    """Filter one source CSV to a snapshot date and write a bronze CSV partition.

    snapshot_date_str is a month start date 'YYYY-MM-DD'. source_key is the key
    into config.SOURCE_FILES that identifies the source CSV. out_subdir is the
    sub directory under the bronze directory for this source, prefix is the
    filename prefix for the partition, and spark is the active SparkSession.
    """
    snapshot_date = datetime.strptime(snapshot_date_str, "%Y-%m-%d")
    out_dir = os.path.join(config.BRONZE_DIR, out_subdir)
    os.makedirs(out_dir, exist_ok=True)

    csv_path = config.SOURCE_FILES[source_key]
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"Source CSV not found: {csv_path}")

    df = spark.read.csv(csv_path, header=True, inferSchema=True).filter(
        col("snapshot_date") == snapshot_date
    )
    row_count = df.count()
    print(f"[bronze:{source_key}] {snapshot_date_str} row count: {row_count}")

    partition = f"{prefix}_{snapshot_date_str.replace('-', '_')}.csv"
    filepath = os.path.join(out_dir, partition)
    df.toPandas().to_csv(filepath, index=False)
    print(f"[bronze:{source_key}] saved to: {filepath}")
    return df


def process_bronze_loan_table(snapshot_date_str, spark):
    """Ingest the loan management system data for one month."""
    return _ingest(snapshot_date_str, "lms", "lms", "bronze_loan_daily", spark)


def process_bronze_clickstream_table(snapshot_date_str, spark):
    """Ingest the clickstream data for one month."""
    return _ingest(snapshot_date_str, "clks", "clks", "bronze_clks_mthly", spark)


def process_bronze_attributes_table(snapshot_date_str, spark):
    """Ingest the customer attributes data for one month."""
    return _ingest(snapshot_date_str, "attr", "attr", "bronze_attr_mthly", spark)


def process_bronze_financials_table(snapshot_date_str, spark):
    """Ingest the customer financials data for one month."""
    return _ingest(snapshot_date_str, "fin", "fin", "bronze_fin_mthly", spark)


def run(snapshot_date_str, spark):
    """Build all four bronze tables for a single snapshot month."""
    process_bronze_loan_table(snapshot_date_str, spark)
    process_bronze_clickstream_table(snapshot_date_str, spark)
    process_bronze_attributes_table(snapshot_date_str, spark)
    process_bronze_financials_table(snapshot_date_str, spark)

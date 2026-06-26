"""Stage runners for the data pipeline.

Each function builds one medallion stage across the full monthly date range
configured in utils.config. They manage their own Spark session so each can
run as an independent Airflow task in its own process.

The full range is processed (not a single execution date) so a single DAG
trigger produces the complete time series the monitoring stage needs. The
stages are idempotent: writes use overwrite mode, so re-runs and backfills are
safe.
"""

from utils import config
from utils.spark_utils import get_spark_session
from utils.date_utils import generate_first_of_month_dates
from scripts.data_pipeline import (
    data_processing_bronze_table as bronze,
    data_processing_silver_table as silver,
    data_processing_gold_table as gold,
)


def run_bronze():
    """Build all bronze tables for every month in the data range."""
    spark = get_spark_session("bronze")
    try:
        for date_str in generate_first_of_month_dates(config.DATA_START, config.DATA_END):
            bronze.run(date_str, spark)
    finally:
        spark.stop()


def run_silver():
    """Build all silver tables for every month in the data range."""
    spark = get_spark_session("silver")
    try:
        for date_str in generate_first_of_month_dates(config.DATA_START, config.DATA_END):
            silver.run(date_str, spark)
    finally:
        spark.stop()


def run_gold():
    """Build all gold tables for every month in the data range."""
    spark = get_spark_session("gold")
    try:
        for date_str in generate_first_of_month_dates(config.DATA_START, config.DATA_END):
            gold.run(date_str, spark)
    finally:
        spark.stop()

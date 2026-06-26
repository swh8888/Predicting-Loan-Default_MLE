"""Shared Spark session factory for the data pipeline stages.

A single helper keeps the Spark configuration consistent across the bronze,
silver and gold stages and keeps memory modest so Spark can run comfortably
inside the Airflow container.
"""

import pyspark


def get_spark_session(app_name="ml_pipeline"):
    """Create (or fetch) a local Spark session.

    Uses local[2] rather than local[*] to keep memory and CPU pressure low
    inside a container running alongside the Airflow scheduler. Driver memory
    is capped for the same reason. Returns the active SparkSession.
    """
    spark = (
        pyspark.sql.SparkSession.builder
        .appName(app_name)
        .master("local[2]")
        .config("spark.driver.memory", "2g")
        .config("spark.sql.shuffle.partitions", "4")
        .config("spark.sql.session.timeZone", "UTC")
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("ERROR")
    return spark

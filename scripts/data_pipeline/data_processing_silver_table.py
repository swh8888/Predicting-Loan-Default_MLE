"""Silver layer: cleaning, type enforcement and feature engineering.

Adapted from Sample Assignment 2 (Tan Yin Yun). Each function reads a bronze
CSV partition for one snapshot month, applies cleaning and engineered features,
and writes a parquet partition under datamart/silver/<source>/.
"""

import os
import re
from datetime import datetime

import pyspark.sql.functions as F
from pyspark.sql.functions import col
from pyspark.sql.types import StringType, IntegerType, FloatType, DateType

from utils import config


def process_silver_loan_table(snapshot_date_str, spark):
    """Clean loan data and derive month-on-book and days-past-due."""
    bronze_dir = os.path.join(config.BRONZE_DIR, "lms")
    silver_dir = os.path.join(config.SILVER_DIR, "lms")
    os.makedirs(silver_dir, exist_ok=True)

    partition = f"bronze_loan_daily_{snapshot_date_str.replace('-', '_')}.csv"
    filepath = os.path.join(bronze_dir, partition)
    df = spark.read.csv(filepath, header=True, inferSchema=True)
    print(f"[silver:lms] loaded {filepath} row count: {df.count()}")

    column_type_map = {
        "loan_id": StringType(),
        "Customer_ID": StringType(),
        "loan_start_date": DateType(),
        "tenure": IntegerType(),
        "installment_num": IntegerType(),
        "loan_amt": FloatType(),
        "due_amt": FloatType(),
        "paid_amt": FloatType(),
        "overdue_amt": FloatType(),
        "balance": FloatType(),
        "snapshot_date": DateType(),
    }
    for column, new_type in column_type_map.items():
        df = df.withColumn(column, col(column).cast(new_type))

    # month on book
    df = df.withColumn("mob", col("installment_num").cast(IntegerType()))

    # days past due
    df = df.withColumn(
        "installments_missed",
        F.ceil(col("overdue_amt") / col("due_amt")).cast(IntegerType()),
    ).fillna(0)
    df = df.withColumn(
        "first_missed_date",
        F.when(
            col("installments_missed") > 0,
            F.add_months(col("snapshot_date"), -1 * col("installments_missed")),
        ).cast(DateType()),
    )
    df = df.withColumn(
        "dpd",
        F.when(
            col("overdue_amt") > 0.0,
            F.datediff(col("snapshot_date"), col("first_missed_date")),
        ).otherwise(0).cast(IntegerType()),
    )

    partition = f"silver_loan_daily_{snapshot_date_str.replace('-', '_')}.parquet"
    out = os.path.join(silver_dir, partition)
    df.write.mode("overwrite").parquet(out)
    print(f"[silver:lms] saved to: {out}")
    return df


def process_silver_clickstream_table(snapshot_date_str, spark):
    """Clean clickstream features, clip negatives to zero."""
    bronze_dir = os.path.join(config.BRONZE_DIR, "clks")
    silver_dir = os.path.join(config.SILVER_DIR, "clks")
    os.makedirs(silver_dir, exist_ok=True)

    partition = f"bronze_clks_mthly_{snapshot_date_str.replace('-', '_')}.csv"
    filepath = os.path.join(bronze_dir, partition)
    df = spark.read.csv(filepath, header=True, inferSchema=True)
    print(f"[silver:clks] loaded {filepath} row count: {df.count()}")

    feature_cols = [f"fe_{i}" for i in range(1, 21)]
    for c in feature_cols:
        df = df.withColumn(c, col(c).cast(IntegerType()))
    df = df.withColumn("Customer_ID", col("Customer_ID").cast(StringType()))
    df = df.withColumn("snapshot_date", col("snapshot_date").cast(DateType()))

    # clip negatives to zero
    for c in feature_cols:
        df = df.withColumn(c, F.when(F.col(c) < 0, 0).otherwise(F.col(c)))

    partition = f"silver_clks_mthly_{snapshot_date_str.replace('-', '_')}.parquet"
    out = os.path.join(silver_dir, partition)
    df.write.mode("overwrite").parquet(out)
    print(f"[silver:clks] saved to: {out}")
    return df


def process_silver_attributes_table(snapshot_date_str, spark):
    """Clean customer attribute fields (name, age, SSN, occupation)."""
    bronze_dir = os.path.join(config.BRONZE_DIR, "attr")
    silver_dir = os.path.join(config.SILVER_DIR, "attr")
    os.makedirs(silver_dir, exist_ok=True)

    partition = f"bronze_attr_mthly_{snapshot_date_str.replace('-', '_')}.csv"
    filepath = os.path.join(bronze_dir, partition)
    df = spark.read.csv(filepath, header=True, inferSchema=True)
    print(f"[silver:attr] loaded {filepath} row count: {df.count()}")

    def clean_name(name):
        if name is None:
            return None
        return re.sub(r"[^A-Za-z .'-]", "", name).strip()

    clean_name_udf = F.udf(clean_name, StringType())
    df = df.withColumn("Name", clean_name_udf(F.col("Name")))

    df = df.withColumn("Age", F.regexp_replace(F.col("Age").cast(StringType()), r"\D", ""))
    df = df.withColumn("Age", F.col("Age").cast(IntegerType()))
    df = df.withColumn(
        "Age",
        F.when((F.col("Age") >= 0) & (F.col("Age") <= 100), F.col("Age")).otherwise(None),
    )

    valid_ssn = r"^\d{3}-\d{2}-\d{4}$"
    df = df.withColumn("SSN", F.when(F.col("SSN").rlike(valid_ssn), F.col("SSN")).otherwise(None))

    df = df.withColumn("Occupation", F.when(F.col("Occupation") == "_______", None).otherwise(F.col("Occupation")))
    df = df.withColumn("Occupation", F.when(F.col("Occupation") == "Media_Manager", "Media Manager").otherwise(F.col("Occupation")))

    partition = f"silver_attr_mthly_{snapshot_date_str.replace('-', '_')}.parquet"
    out = os.path.join(silver_dir, partition)
    df.write.mode("overwrite").parquet(out)
    print(f"[silver:attr] saved to: {out}")
    return df


def process_silver_financials_table(snapshot_date_str, spark):
    """Clean financial fields and engineer credit-risk features."""
    bronze_dir = os.path.join(config.BRONZE_DIR, "fin")
    silver_dir = os.path.join(config.SILVER_DIR, "fin")
    os.makedirs(silver_dir, exist_ok=True)

    partition = f"bronze_fin_mthly_{snapshot_date_str.replace('-', '_')}.csv"
    filepath = os.path.join(bronze_dir, partition)
    df = spark.read.csv(filepath, header=True, inferSchema=True)
    print(f"[silver:fin] loaded {filepath} row count: {df.count()}")

    cols_decimal3 = [
        "Annual_Income", "Monthly_Inhand_Salary", "Outstanding_Debt",
        "Total_EMI_per_month", "Amount_invested_monthly", "Monthly_Balance",
    ]
    for c in cols_decimal3:
        df = df.withColumn(c, F.regexp_replace(F.col(c).cast("string"), r"[^\d.]", ""))
        df = df.withColumn(c, F.round(F.col(c).cast("double"), 3))
        df = df.withColumn(c, F.when(F.col(c) < 0, None).otherwise(F.col(c)))

    cols_integer = [
        "Num_Bank_Accounts", "Num_Credit_Card", "Num_of_Loan",
        "Delay_from_due_date", "Num_of_Delayed_Payment",
        "Num_Credit_Inquiries", "Interest_Rate",
    ]
    for c in cols_integer:
        df = df.withColumn(c, F.regexp_replace(F.col(c).cast("string"), r"[^\d]", ""))
        df = df.withColumn(c, F.col(c).cast("int"))
        df = df.withColumn(c, F.when(F.col(c) < 0, None).otherwise(F.col(c)))

    def convert_to_months(s):
        if s is None:
            return None
        m = re.match(r"(\d+) Years and (\d+) Months", s)
        if m:
            return int(m.group(1)) * 12 + int(m.group(2))
        return None

    convert_udf = F.udf(convert_to_months, IntegerType())
    df = df.withColumn("Credit_History_Age", convert_udf(F.col("Credit_History_Age")))

    cols_float = ["Changed_Credit_Limit", "Credit_Utilization_Ratio"]
    for c in cols_float:
        df = df.withColumn(c, F.regexp_replace(F.col(c).cast("string"), r"[^\d.]", ""))
        df = df.withColumn(c, F.col(c).cast("double"))
    df = df.withColumn(
        "Credit_Utilization_Ratio",
        F.when(F.col("Credit_Utilization_Ratio") < 0, None).otherwise(F.col("Credit_Utilization_Ratio")),
    )

    outlier_caps = {
        "Num_Bank_Accounts": 10, "Num_Credit_Card": 10, "Interest_Rate": 34,
        "Num_of_Loan": 9, "Num_of_Delayed_Payment": 47, "Num_Credit_Inquiries": 26,
    }
    for colname, cap in outlier_caps.items():
        df = df.withColumn(colname, F.when(F.col(colname) > cap, cap).otherwise(F.col(colname)))

    credit_mix_mapping = ["Bad", "Standard", "Good"]
    df = df.withColumn("Credit_Mix", F.when(F.col("Credit_Mix").isin(credit_mix_mapping), F.col("Credit_Mix")).otherwise(None))
    df = df.withColumn(
        "Credit_Mix",
        F.when(F.col("Credit_Mix") == "Bad", 0)
        .when(F.col("Credit_Mix") == "Standard", 1)
        .when(F.col("Credit_Mix") == "Good", 2)
        .cast("int"),
    )

    df = df.withColumn(
        "Payment_of_Min_Amount",
        F.when(F.col("Payment_of_Min_Amount") == "Yes", True)
        .when(F.col("Payment_of_Min_Amount") == "No", False)
        .otherwise(None),
    )

    valid_pb = [
        "High_spent_Small_value_payments", "High_spent_Medium_value_payments",
        "High_spent_Large_value_payments", "Low_spent_Small_value_payments",
        "Low_spent_Medium_value_payments", "Low_spent_Large_value_payments",
    ]
    df = df.withColumn("Payment_Behaviour", F.when(F.col("Payment_Behaviour").isin(valid_pb), F.col("Payment_Behaviour")).otherwise(None))
    df = df.withColumn(
        "Payment_Behaviour",
        F.when(F.col("Payment_Behaviour") == "Low_spent_Small_value_payments", 0)
        .when(F.col("Payment_Behaviour") == "Low_spent_Medium_value_payments", 1)
        .when(F.col("Payment_Behaviour") == "Low_spent_Large_value_payments", 2)
        .when(F.col("Payment_Behaviour") == "High_spent_Small_value_payments", 3)
        .when(F.col("Payment_Behaviour") == "High_spent_Medium_value_payments", 4)
        .when(F.col("Payment_Behaviour") == "High_spent_Large_value_payments", 5)
        .cast("int"),
    )

    # Engineered credit-risk features
    df = df.withColumn("Num_Fin_Pdts", F.col("Num_Bank_Accounts") + F.col("Num_Credit_Card") + F.col("Num_of_Loan"))
    df = df.withColumn("Loans_per_Credit_Item", F.col("Num_of_Loan") / (F.col("Num_Bank_Accounts") + F.col("Num_Credit_Card") + F.lit(1)))
    df = df.withColumn("Debt_to_Salary", F.col("Outstanding_Debt") / (F.col("Monthly_Inhand_Salary") + F.lit(1)))
    df = df.withColumn("EMI_to_Salary", F.col("Total_EMI_per_month") / (F.col("Monthly_Inhand_Salary") + F.lit(1)))
    df = df.withColumn("Repayment_Ability", F.col("Monthly_Inhand_Salary") - F.col("Total_EMI_per_month"))
    df = df.withColumn("Loan_Extent", F.col("Delay_from_due_date") * F.col("Num_of_Loan"))

    partition = f"silver_fin_mthly_{snapshot_date_str.replace('-', '_')}.parquet"
    out = os.path.join(silver_dir, partition)
    df.write.mode("overwrite").parquet(out)
    print(f"[silver:fin] saved to: {out}")
    return df


def run(snapshot_date_str, spark):
    """Build all four silver tables for a single snapshot month."""
    process_silver_loan_table(snapshot_date_str, spark)
    process_silver_clickstream_table(snapshot_date_str, spark)
    process_silver_attributes_table(snapshot_date_str, spark)
    process_silver_financials_table(snapshot_date_str, spark)

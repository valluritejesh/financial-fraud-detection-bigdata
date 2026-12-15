from pyspark.sql import SparkSession
from pyspark.sql.functions import (
    col, regexp_replace, trim, upper,
    when, count, avg, sum, min, max
)

# 1. Initialize Spark
spark = SparkSession.builder \
    .appName("Financial Fraud Detection Analytics") \
    .getOrCreate()

spark.sparkContext.setLogLevel("WARN")

print("\n======================================")
print(" FINANCIAL FRAUD DETECTION PLATFORM")
print("======================================")

# 2. Read dataset from HDFS
input_path = "hdfs:///financial-fraud/dataset/card_transaction.v1.csv"

raw_df = spark.read \
    .option("header", "true") \
    .option("inferSchema", "false") \
    .csv(input_path)

print("\nDataset Columns:")
print(raw_df.columns)

# 3. Clean transaction amount
clean_df = raw_df.withColumn(
    "Amount",
    regexp_replace(trim(col("Amount")), "[$,]", "").cast("double")
)

# 4. Convert numerical columns
for column in ["Year", "Month", "Day", "MCC"]:
    clean_df = clean_df.withColumn(
        column, col(column).cast("integer")
    )

# 5. Encode fraud labels
clean_df = clean_df.withColumn(
    "Fraud_Label",
    when(upper(trim(col("Is Fraud?"))) == "YES", 1)
    .when(upper(trim(col("Is Fraud?"))) == "NO", 0)
    .otherwise(None)
)

# 6. Handle missing error information
clean_df = clean_df.fillna({"Errors?": "No Error"})

# 7. Display cleaned records
print("\nCLEANED TRANSACTION RECORDS")

clean_df.select(
    "User", "Amount", "Use Chip",
    "Merchant City", "Is Fraud?", "Fraud_Label"
).show(10, truncate=False)

# 8. Fraud distribution
print("\nFRAUD DISTRIBUTION")

clean_df.groupBy("Fraud_Label") \
    .agg(count("*").alias("Transaction_Count")) \
    .show()

# 9. Overall transaction statistics
print("\nTRANSACTION STATISTICS")

clean_df.agg(
    count("*").alias("Total_Transactions"),
    sum("Fraud_Label").alias("Fraudulent_Transactions"),
    avg("Amount").alias("Average_Amount"),
    min("Amount").alias("Minimum_Amount"),
    max("Amount").alias("Maximum_Amount")
).show(truncate=False)

# 10. Fraud percentage
print("\nFRAUD PERCENTAGE")

clean_df.agg(
    (avg("Fraud_Label") * 100).alias("Fraud_Percentage")
).show()

print("\n======================================")
print(" FRAUD ANALYTICS COMPLETED")
print("======================================")

spark.stop()

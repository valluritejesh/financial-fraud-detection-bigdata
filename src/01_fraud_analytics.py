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


# 11. Generate CSV Results and SVG Visualization

import csv
import os
import builtins

results_dir = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "results"
)
os.makedirs(results_dir, exist_ok=True)

print("\nGENERATING FRAUD ANALYTICS RESULTS")

fraud_data = clean_df.groupBy("Fraud_Label") \
    .agg(count("*").alias("Transaction_Count")) \
    .collect()

counts = {row["Fraud_Label"]: row["Transaction_Count"] for row in fraud_data}

fraud_count = counts.get(1, 0)
legitimate_count = counts.get(0, 0)
total_transactions = builtins.sum(counts.values())

fraud_percentage = (
    fraud_count / total_transactions * 100
    if total_transactions else 0
)

# Save overall fraud summary
with open(os.path.join(results_dir, "fraud_summary.csv"), "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["Transaction_Type", "Transaction_Count"])
    writer.writerow(["Fraudulent", fraud_count])
    writer.writerow(["Legitimate", legitimate_count])

# Save fraud by year
year_data = clean_df.filter(col("Fraud_Label") == 1) \
    .groupBy("Year").agg(count("*").alias("Fraud_Count")) \
    .orderBy("Year").collect()

with open(os.path.join(results_dir, "fraud_by_year.csv"), "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["Year", "Fraud_Count"])
    for row in year_data:
        writer.writerow([row["Year"], row["Fraud_Count"]])

# Save fraud by month
month_data = clean_df.filter(col("Fraud_Label") == 1) \
    .groupBy("Month").agg(count("*").alias("Fraud_Count")) \
    .orderBy("Month").collect()

with open(os.path.join(results_dir, "fraud_by_month.csv"), "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["Month", "Fraud_Count"])
    for row in month_data:
        writer.writerow([row["Month"], row["Fraud_Count"]])

print("CSV result files generated.")

# Generate SVG dashboard without external visualization libraries
svg = [
    '<svg xmlns="http://www.w3.org/2000/svg" width="1100" height="1000">',
    '<rect width="100%" height="100%" fill="#101827"/>',
    '<text x="550" y="45" text-anchor="middle" fill="white" font-size="27" font-weight="bold">FINANCIAL FRAUD ANALYTICS DASHBOARD</text>'
]

cards = [
    ("TOTAL TRANSACTIONS", total_transactions),
    ("FRAUDULENT", fraud_count),
    ("LEGITIMATE", legitimate_count),
    ("FRAUD RATE", f"{fraud_percentage:.3f}%")
]

for i, (title, value) in enumerate(cards):
    x = 25 + i * 270
    svg.append(f'<rect x="{x}" y="80" width="245" height="110" rx="10" fill="#243247"/>')
    svg.append(f'<text x="{x+122}" y="120" text-anchor="middle" fill="#9fb3c8" font-size="14">{title}</text>')
    svg.append(f'<text x="{x+122}" y="160" text-anchor="middle" fill="white" font-size="23" font-weight="bold">{value}</text>')

def draw_bars(data, title, x_start, y_start):
    svg.append(f'<text x="{x_start}" y="{y_start}" fill="white" font-size="21" font-weight="bold">{title}</text>')

    if not data:
        svg.append(f'<text x="{x_start}" y="{y_start+35}" fill="white">No data available</text>')
        return

    maximum = builtins.max(value for label, value in data) or 1

    for i, (label, value) in enumerate(data):
        y = y_start + 30 + i * 25
        width = builtins.max(2, value / maximum * 350)
        svg.append(f'<text x="{x_start}" y="{y+15}" fill="white" font-size="13">{label}</text>')
        svg.append(f'<rect x="{x_start+100}" y="{y}" width="{width:.2f}" height="18" rx="3" fill="#20c997"/>')
        svg.append(f'<text x="{x_start+110+width}" y="{y+14}" fill="white" font-size="12">{value}</text>')

year_values = [(str(r["Year"]), r["Fraud_Count"]) for r in year_data]
month_values = [(str(r["Month"]), r["Fraud_Count"]) for r in month_data]

draw_bars(year_values, "FRAUD BY YEAR", 60, 250)
draw_bars(month_values, "FRAUD BY MONTH", 580, 250)

svg.append('</svg>')

with open(os.path.join(results_dir, "fraud_visualization.svg"), "w") as f:
    f.write("\n".join(svg))

print("SVG visualization generated.")
print("All result files saved in:", results_dir)

print("\n======================================")
print(" FRAUD ANALYTICS COMPLETED")
print("======================================")


spark.stop()

import sys
import os
from pathlib import Path

# Add base directory to python path
sys.path.append(str(Path(__file__).resolve().parent.parent.parent))

# Set JAVA_HOME programmatically for Spark
if "JAVA_HOME" not in os.environ:
    for path in ["/usr/lib/jvm/java-8-openjdk-amd64", "/usr/lib/jvm/java-11-openjdk-amd64", "/usr/lib/jvm/java-17-openjdk-amd64", "/opt/homebrew/opt/openjdk"]:
        if os.path.exists(path):
            os.environ["JAVA_HOME"] = path
            break
if "JAVA_HOME" in os.environ:
    os.environ["PATH"] = f"{os.environ['JAVA_HOME']}/bin:" + os.environ["PATH"]

os.environ["PYSPARK_PYTHON"] = sys.executable
os.environ["PYSPARK_DRIVER_PYTHON"] = sys.executable

from pyspark.sql import SparkSession
import pyspark.sql.functions as F

from config.settings import (
    CLEANED_PARQUET_PATH,
    FEATURED_PARQUET_PATH,
    SPARK_APP_NAME,
    SPARK_MASTER
)

def create_spark_session():
    return SparkSession.builder \
        .appName(SPARK_APP_NAME) \
        .master(SPARK_MASTER) \
        .config("spark.driver.memory", "4g") \
        .config("spark.executor.memory", "4g") \
        .config("spark.sql.session.timeZone", "America/Chicago") \
        .getOrCreate()

def engineer_features():
    spark = create_spark_session()
    print("Spark Session created successfully for Feature Engineering.")
    
    if not CLEANED_PARQUET_PATH.exists():
        print(f"Error: Cleaned Parquet file not found at {CLEANED_PARQUET_PATH}")
        print("Please run clean_data.py first.")
        sys.exit(1)
        
    print(f"Reading cleaned data from: {CLEANED_PARQUET_PATH}...")
    df = spark.read.parquet(str(CLEANED_PARQUET_PATH))
    
    print("Engineering temporal features...")
    # Extract time-based features
    df = df.withColumn("hour", F.hour(F.col("parsed_date"))) \
           .withColumn("day_of_week", F.dayofweek(F.col("parsed_date"))) \
           .withColumn("month", F.month(F.col("parsed_date")))
           
    # is_weekend: 1 if Sunday (1) or Saturday (7), else 0
    df = df.withColumn("is_weekend", F.when(F.col("day_of_week").isin([1, 7]), 1).otherwise(0))
    
    # is_night: 1 if hour >= 20 (8 PM) or hour < 6 (6 AM), else 0
    df = df.withColumn("is_night", F.when((F.col("hour") >= 20) | (F.col("hour") < 6), 1).otherwise(0))
    
    # Check counts
    print(f"Features engineered. Total columns: {len(df.columns)}")
    print("Sample record features:")
    df.select("parsed_date", "hour", "day_of_week", "month", "is_weekend", "is_night").show(5, truncate=False)
    
    # Write to Parquet format (overwrite if exists)
    print(f"Writing feature-engineered data to Parquet at: {FEATURED_PARQUET_PATH}...")
    df.write.mode("overwrite").parquet(str(FEATURED_PARQUET_PATH))
    print("Feature engineering completed and data saved successfully!")
    
    spark.stop()

if __name__ == "__main__":
    engineer_features()

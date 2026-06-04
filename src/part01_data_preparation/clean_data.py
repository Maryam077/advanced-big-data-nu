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
from pyspark.sql.types import *

from config.settings import (
    RAW_CSV_PATH, 
    CLEANED_PARQUET_PATH, 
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

def clean_data():
    spark = create_spark_session()
    print("Spark Session created successfully.")
    
    if not RAW_CSV_PATH.exists():
        print(f"Error: Raw data file not found at {RAW_CSV_PATH}")
        print("Please run download_data.py first.")
        sys.exit(1)
        
    print(f"Reading raw data from: {RAW_CSV_PATH}...")
    
    # Read CSV with string schema first to prevent parser errors
    df = spark.read.option("header", "true").csv(str(RAW_CSV_PATH))
    print(f"Loaded {df.count()} records.")
    
    # Normalize column names (Title Case with spaces -> snake_case)
    # Check if headers contain spaces or uppercase letters and convert them
    original_cols = df.columns
    new_cols = [c.strip().lower().replace(" ", "_") for c in original_cols]
    for orig, new in zip(original_cols, new_cols):
        df = df.withColumnRenamed(orig, new)
        
    print("Standardized column names to snake_case:")
    print(df.columns)
    
    # 1. Deduplicate records
    print("Removing duplicate records based on 'id' and 'case_number'...")
    df = df.dropDuplicates(["id"])
    if "case_number" in df.columns:
        df = df.dropDuplicates(["case_number"])
        
    # 2. Check for missing critical values
    print("Filtering rows with missing date or primary_type...")
    df = df.filter(df.date.isNotNull() & df.primary_type.isNotNull())
    
    # 3. Handle data types and missing values
    print("Handling data types and missing values...")
    
    # Cast basic numeric columns
    df = df.withColumn("id", F.col("id").cast(IntegerType())) \
           .withColumn("year", F.col("year").cast(IntegerType())) \
           .withColumn("ward", F.col("ward").cast(IntegerType())) \
           .withColumn("community_area", F.col("community_area").cast(IntegerType())) \
           .withColumn("x_coordinate", F.col("x_coordinate").cast(DoubleType())) \
           .withColumn("y_coordinate", F.col("y_coordinate").cast(DoubleType())) \
           .withColumn("latitude", F.col("latitude").cast(DoubleType())) \
           .withColumn("longitude", F.col("longitude").cast(DoubleType()))
           
    # Clean boolean / arrest / domestic indicators to binary (0/1)
    def clean_bool(col_name):
        return F.when(
            F.col(col_name).cast("string").rlike("(?i)^(true|t|yes|y|1)$"), 1
        ).otherwise(0)
        
    df = df.withColumn("arrest", clean_bool("arrest"))
    df = df.withColumn("domestic", clean_bool("domestic"))
    
    # Handle date casting (handle SODA ISO format and Standard CSV format)
    # SODA API: 2024-01-01T00:00:00.000
    # Portal CSV: 01/01/2024 12:00:00 AM
    df = df.withColumn(
        "parsed_date",
        F.coalesce(
            F.to_timestamp(F.col("date"), "yyyy-MM-dd'T'HH:mm:ss.SSS"),
            F.to_timestamp(F.col("date"), "yyyy-MM-dd'T'HH:mm:ss"),
            F.to_timestamp(F.col("date"), "MM/dd/yyyy hh:mm:ss a"),
            F.to_timestamp(F.col("date"), "MM/dd/yyyy HH:mm:ss")
        )
    )
    
    # Drop rows where date parsing failed
    df = df.filter(F.col("parsed_date").isNotNull())
    
    # Fill remaining missing values for categories
    df = df.na.fill({
        "location_description": "UNKNOWN",
        "description": "UNKNOWN",
        "district": "UNKNOWN",
        "beat": "UNKNOWN",
        "ward": -1,
        "community_area": -1
    })
    
    # Add status printout
    print(f"Data cleaned. Count after cleaning: {df.count()}")
    
    # Write to Parquet format (overwrite if exists)
    print(f"Writing cleaned data to Parquet at: {CLEANED_PARQUET_PATH}...")
    df.write.mode("overwrite").parquet(str(CLEANED_PARQUET_PATH))
    print("Writing completed successfully!")
    
    spark.stop()

if __name__ == "__main__":
    clean_data()

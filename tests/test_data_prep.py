import unittest
import os
import sys
from pathlib import Path

# Add base directory to python path
sys.path.append(str(Path(__file__).resolve().parent.parent))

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
from pyspark.sql.types import StructType, StructField, StringType, IntegerType

class TestDataPreparation(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Create a local Spark session for testing
        cls.spark = SparkSession.builder \
            .appName("TestChicagoCrimeDataPrep") \
            .master("local[1]") \
            .config("spark.sql.session.timeZone", "America/Chicago") \
            .getOrCreate()

    @classmethod
    def tearDownClass(cls):
        cls.spark.stop()

    def test_date_parsing_and_temporal_features(self):
        # Prepare sample data representing different date formats
        schema = StructType([
            StructField("id", IntegerType(), True),
            StructField("date", StringType(), True),
            StructField("arrest", StringType(), True),
            StructField("domestic", StringType(), True)
        ])
        
        # Test cases:
        # Row 1: SODA format, night, weekday, arrested
        # Row 2: Standard portal format, afternoon, weekend, domestic
        test_data = [
            (1, "2024-01-01T22:30:00.000", "true", "false"),
            (2, "01/06/2024 02:15:00 PM", "false", "true")
        ]
        
        df = self.spark.createDataFrame(test_data, schema)
        
        # 1. Parse date
        df_parsed = df.withColumn(
            "parsed_date",
            F.coalesce(
                F.to_timestamp(F.col("date"), "yyyy-MM-dd'T'HH:mm:ss.SSS"),
                F.to_timestamp(F.col("date"), "MM/dd/yyyy hh:mm:ss a")
            )
        )
        
        results = df_parsed.collect()
        self.assertIsNotNone(results[0]["parsed_date"])
        self.assertIsNotNone(results[1]["parsed_date"])
        
        # 2. Extract temporal features
        df_features = df_parsed \
            .withColumn("hour", F.hour(F.col("parsed_date"))) \
            .withColumn("day_of_week", F.dayofweek(F.col("parsed_date"))) \
            .withColumn("month", F.month(F.col("parsed_date"))) \
            .withColumn("is_weekend", F.when(F.col("day_of_week").isin([1, 7]), 1).otherwise(0)) \
            .withColumn("is_night", F.when((F.col("hour") >= 20) | (F.col("hour") < 6), 1).otherwise(0))
            
        feat_results = df_features.collect()
        
        # First row details:
        # Date: 2024-01-01T22:30:00 (Monday, day_of_week = 2)
        # Hour: 22 (night=1, weekend=0)
        self.assertEqual(feat_results[0]["hour"], 22)
        self.assertEqual(feat_results[0]["day_of_week"], 2)
        self.assertEqual(feat_results[0]["is_weekend"], 0)
        self.assertEqual(feat_results[0]["is_night"], 1)
        self.assertEqual(feat_results[0]["month"], 1)
        
        # Second row details:
        # Date: 01/06/2024 02:15:00 PM (Saturday, day_of_week = 7)
        # Hour: 14 (night=0, weekend=1)
        self.assertEqual(feat_results[1]["hour"], 14)
        self.assertEqual(feat_results[1]["day_of_week"], 7)
        self.assertEqual(feat_results[1]["is_weekend"], 1)
        self.assertEqual(feat_results[1]["is_night"], 0)
        self.assertEqual(feat_results[1]["month"], 1)

    def test_boolean_casting(self):
        schema = StructType([
            StructField("arrest", StringType(), True),
            StructField("domestic", StringType(), True)
        ])
        
        # Various representation formats
        test_data = [
            ("true", "false"),
            ("t", "f"),
            ("1", "0"),
            ("yes", "no"),
            ("Y", "N")
        ]
        
        df = self.spark.createDataFrame(test_data, schema)
        
        def clean_bool(col_name):
            return F.when(
                F.col(col_name).cast("string").rlike("(?i)^(true|t|yes|y|1)$"), 1
            ).otherwise(0)
            
        df_cleaned = df.withColumn("arrest", clean_bool("arrest")) \
                       .withColumn("domestic", clean_bool("domestic"))
                       
        results = df_cleaned.collect()
        
        for r in results:
            self.assertEqual(r["arrest"], 1)
            self.assertEqual(r["domestic"], 0)

if __name__ == "__main__":
    unittest.main()

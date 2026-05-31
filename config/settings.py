import os
from pathlib import Path

# Base Directories
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
OUTPUTS_DIR = BASE_DIR / "outputs"
FIGURES_DIR = OUTPUTS_DIR / "figures"
MODELS_DIR = OUTPUTS_DIR / "models"
REPORTS_DIR = OUTPUTS_DIR / "reports"

# Create directories if they do not exist
for directory in [RAW_DATA_DIR, PROCESSED_DATA_DIR, FIGURES_DIR, MODELS_DIR, REPORTS_DIR]:
    directory.mkdir(parents=True, exist_ok=True)

# Dataset details
DATASET_YEAR = 2024
RAW_CSV_PATH = RAW_DATA_DIR / f"chicago_crimes_{DATASET_YEAR}.csv"
CLEANED_PARQUET_PATH = PROCESSED_DATA_DIR / f"chicago_crimes_{DATASET_YEAR}_cleaned.parquet"
FEATURED_PARQUET_PATH = PROCESSED_DATA_DIR / f"chicago_crimes_{DATASET_YEAR}_featured.parquet"

# SQLite DB for streaming outputs (used by Dashboard)
STREAMING_DB_PATH = DATA_DIR / "streaming_results.db"

# Kafka Settings
KAFKA_BOOTSTRAP_SERVERS = "localhost:9092"
KAFKA_TOPIC_RAW = "chicago-crimes-raw"
KAFKA_TOPIC_PROCESSED = "chicago-crimes-processed"

# Spark Settings
SPARK_APP_NAME = "ChicagoCrimeAnalytics"
SPARK_MASTER = "local[*]"

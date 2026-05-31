import sys
import json
import sqlite3
import time
from pathlib import Path
from kafka import KafkaConsumer
from kafka.errors import NoBrokersAvailable

# Add base directory to python path
sys.path.append(str(Path(__file__).resolve().parent.parent.parent))

from config.settings import (
    KAFKA_BOOTSTRAP_SERVERS,
    KAFKA_TOPIC_PROCESSED,
    STREAMING_DB_PATH
)

def init_db():
    print(f"Initializing SQLite database at: {STREAMING_DB_PATH}...")
    STREAMING_DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    
    conn = sqlite3.connect(STREAMING_DB_PATH)
    cursor = conn.cursor()
    
    # Create tables
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS streaming_metrics (
            window_start TEXT,
            window_end TEXT,
            metric_name TEXT,
            key_field TEXT,
            metric_value REAL,
            UNIQUE(window_start, window_end, metric_name, key_field)
        )
    """)
    conn.commit()
    conn.close()
    print("Database schema verified.")

def get_kafka_consumer():
    print(f"Connecting to Kafka brokers at: {KAFKA_BOOTSTRAP_SERVERS}...")
    retries = 5
    while retries > 0:
        try:
            consumer = KafkaConsumer(
                KAFKA_TOPIC_PROCESSED,
                bootstrap_servers=KAFKA_BOOTSTRAP_SERVERS,
                group_id='sqlite-sink-consumer',
                auto_offset_reset='latest',
                value_serializer=lambda m: json.loads(m.decode('utf-8'))
            )
            print("Connected to Kafka successfully!")
            return consumer
        except NoBrokersAvailable:
            print("Kafka broker not available. Retrying in 5 seconds...")
            time.sleep(5)
            retries -= 1
    print("Could not connect to Kafka. Is Kafka running?")
    sys.exit(1)

def consume_and_save():
    init_db()
    consumer = get_kafka_consumer()
    
    print(f"Subscribed to topic: {KAFKA_TOPIC_PROCESSED}. Waiting for messages...")
    
    conn = sqlite3.connect(STREAMING_DB_PATH)
    cursor = conn.cursor()
    
    try:
        for msg in consumer:
            data = msg.value
            
            # Extract fields
            # PyFlink window dates are represented as strings like "2026-05-31 09:20:00"
            window_start = data.get('window_start')
            window_end = data.get('window_end')
            metric_name = data.get('metric_name')
            key_field = data.get('key_field')
            metric_value = data.get('metric_value')
            
            if not all([window_start, window_end, metric_name, key_field]) or metric_value is None:
                print(f"Malformed message received: {data}")
                continue
                
            # Insert into database (replace if exists)
            try:
                cursor.execute("""
                    INSERT OR REPLACE INTO streaming_metrics 
                    (window_start, window_end, metric_name, key_field, metric_value) 
                    VALUES (?, ?, ?, ?, ?)
                """, (window_start, window_end, metric_name, key_field, float(metric_value)))
                conn.commit()
                print(f"Saved Metric: {metric_name} | Key: {key_field} | Value: {metric_value} | Window: {window_start} to {window_end}")
            except sqlite3.Error as db_err:
                print(f"Database error writing record: {db_err}")
                
    except KeyboardInterrupt:
        print("\nStopping Consumer...")
    finally:
        conn.close()
        consumer.close()
        print("Database connection closed. Consumer stopped.")

if __name__ == "__main__":
    consume_and_save()

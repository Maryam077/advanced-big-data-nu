import sys
import json
import time
from pathlib import Path
import pandas as pd
from kafka import KafkaProducer
from kafka.errors import NoBrokersAvailable

# Add base directory to python path
sys.path.append(str(Path(__file__).resolve().parent.parent.parent))

from config.settings import (
    CLEANED_PARQUET_PATH,
    KAFKA_BOOTSTRAP_SERVERS,
    KAFKA_TOPIC_RAW
)

def get_kafka_producer():
    print(f"Connecting to Kafka brokers at: {KAFKA_BOOTSTRAP_SERVERS}...")
    retries = 5
    while retries > 0:
        try:
            producer = KafkaProducer(
                bootstrap_servers=KAFKA_BOOTSTRAP_SERVERS,
                value_serializer=lambda v: json.dumps(v, default=str).encode('utf-8')
            )
            print("Connected to Kafka successfully!")
            return producer
        except NoBrokersAvailable:
            print("Kafka broker not available. Retrying in 5 seconds...")
            time.sleep(5)
            retries -= 1
    print("Could not connect to Kafka. Is Kafka running in Docker?")
    sys.exit(1)

def start_streaming(speedup=3600):
    """
    Reads historical data and streams it to Kafka.
    speedup=3600 means 1 hour of real data streams in 1 second.
    """
    if not CLEANED_PARQUET_PATH.exists():
        print(f"Error: Cleaned Parquet file not found at {CLEANED_PARQUET_PATH}")
        print("Please run clean_data.py first.")
        sys.exit(1)
        
    print(f"Reading historical data from: {CLEANED_PARQUET_PATH}...")
    # Read Parquet using pandas/pyarrow
    df = pd.read_parquet(CLEANED_PARQUET_PATH)
    
    # Sort by date to simulate real chronological order
    print("Sorting records chronologically...")
    df = df.sort_values(by='parsed_date').reset_index(drop=True)
    
    producer = get_kafka_producer()
    
    total_records = len(df)
    print(f"Loaded {total_records} records. Starting simulation...")
    print(f"Simulation speedup factor: {speedup}x (1 hour of data = {3600/speedup:.2f}s)")
    
    sent_count = 0
    start_time = time.time()
    
    # Loop and stream
    for idx, row in df.iterrows():
        # Convert row to dictionary
        record = row.to_dict()
        
        # Publish to Kafka
        producer.send(KAFKA_TOPIC_RAW, record)
        sent_count += 1
        
        if sent_count % 500 == 0:
            elapsed = time.time() - start_time
            print(f"Sent {sent_count}/{total_records} events. Elapsed: {elapsed:.2f}s. Rate: {sent_count/elapsed:.1f} msg/s")
            
        # Simulate delay between records based on date column differences
        if idx < total_records - 1:
            curr_time = pd.to_datetime(row['parsed_date'])
            next_time = pd.to_datetime(df.loc[idx + 1, 'parsed_date'])
            
            time_diff = (next_time - curr_time).total_seconds()
            if time_diff > 0:
                sleep_time = time_diff / speedup
                # Cap the sleep time to prevent long pauses in simulation
                sleep_time = min(sleep_time, 0.1)
                time.sleep(sleep_time)
                
    producer.flush()
    print("Finished streaming all records!")

if __name__ == "__main__":
    # Standard speedup factor of 3600 (1 hour of data per second)
    # This keeps the stream active and aggregates moving quickly
    start_streaming(speedup=7200)

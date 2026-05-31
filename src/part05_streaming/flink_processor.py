import sys
import os
from pathlib import Path

# Add base directory to python path
sys.path.append(str(Path(__file__).resolve().parent.parent.parent))

from pyflink.table import EnvironmentSettings, TableEnvironment

from config.settings import (
    KAFKA_BOOTSTRAP_SERVERS,
    KAFKA_TOPIC_RAW,
    KAFKA_TOPIC_PROCESSED
)

def run_flink_processor():
    print("Initializing Flink Streaming Environment...")
    env_settings = EnvironmentSettings.in_streaming_mode()
    t_env = TableEnvironment.create(env_settings)
    
    # Configure Kafka Connector JAR from Maven Central repository
    # This automatically downloads the JAR, avoiding manual setup issues for the user.
    kafka_jar_url = "https://repo1.maven.org/maven2/org/apache/flink/flink-sql-connector-kafka/3.0.2-1.18/flink-sql-connector-kafka-3.0.2-1.18.jar"
    t_env.get_config().set("pipeline.jars", kafka_jar_url)
    print(f"Set Flink pipeline.jars to: {kafka_jar_url}")

    # 1. Define Kafka Source Table (reading raw events)
    print(f"Creating Kafka source table for topic: {KAFKA_TOPIC_RAW}...")
    t_env.execute_sql(f"""
        CREATE TABLE crime_source (
            id INT,
            primary_type STRING,
            arrest INT,
            domestic INT,
            district STRING,
            parsed_date STRING,
            proc_time AS PROCTIME()
        ) WITH (
            'connector' = 'kafka',
            'topic' = '{KAFKA_TOPIC_RAW}',
            'properties.bootstrap.servers' = '{KAFKA_BOOTSTRAP_SERVERS}',
            'properties.group.id' = 'flink-crime-aggregator',
            'scan.startup.mode' = 'latest-offset',
            'format' = 'json'
        )
    """)

    # 2. Define Kafka Sink Table (writing processed/aggregated results)
    print(f"Creating Kafka sink table for topic: {KAFKA_TOPIC_PROCESSED}...")
    t_env.execute_sql(f"""
        CREATE TABLE crime_sink (
            window_start TIMESTAMP(3),
            window_end TIMESTAMP(3),
            metric_name STRING,
            key_field STRING,
            metric_value DOUBLE
        ) WITH (
            'connector' = 'kafka',
            'topic' = '{KAFKA_TOPIC_PROCESSED}',
            'properties.bootstrap.servers' = '{KAFKA_BOOTSTRAP_SERVERS}',
            'format' = 'json'
        )
    """)

    # 3. Assemble multiple queries in a Statement Set
    statement_set = t_env.create_statement_set()
    
    # Aggregation A: Total crimes per 10-second tumbling window
    # Good for showing real-time crime rate ingestion rate on dashboard
    print("Configuring Query A: Crime rates per 10 seconds...")
    statement_set.add_insert_sql(f"""
        INSERT INTO crime_sink
        SELECT 
            TUMBLE_START(proc_time, INTERVAL '10' SECOND) as window_start,
            TUMBLE_END(proc_time, INTERVAL '10' SECOND) as window_end,
            'crime_count' as metric_name,
            'ALL' as key_field,
            CAST(COUNT(*) AS DOUBLE) as metric_value
        FROM crime_source
        GROUP BY TUMBLE(proc_time, INTERVAL '10' SECOND)
    """)

    # Aggregation B: Arrests per district in a 30-second sliding window, sliding every 10 seconds
    print("Configuring Query B: District arrest rates (sliding window)...")
    statement_set.add_insert_sql(f"""
        INSERT INTO crime_sink
        SELECT 
            HOP_START(proc_time, INTERVAL '10' SECOND, INTERVAL '30' SECOND) as window_start,
            HOP_END(proc_time, INTERVAL '10' SECOND, INTERVAL '30' SECOND) as window_end,
            'district_arrests' as metric_name,
            district as key_field,
            CAST(SUM(arrest) AS DOUBLE) as metric_value
        FROM crime_source
        GROUP BY district, HOP(proc_time, INTERVAL '10' SECOND, INTERVAL '30' SECOND)
    """)

    # Aggregation C: Domestic incident counts in a 20-second tumbling window
    print("Configuring Query C: Domestic incident counts...")
    statement_set.add_insert_sql(f"""
        INSERT INTO crime_sink
        SELECT 
            TUMBLE_START(proc_time, INTERVAL '20' SECOND) as window_start,
            TUMBLE_END(proc_time, INTERVAL '20' SECOND) as window_end,
            'domestic_count' as metric_name,
            'ALL' as key_field,
            CAST(SUM(domestic) AS DOUBLE) as metric_value
        FROM crime_source
        GROUP BY TUMBLE(proc_time, INTERVAL '20' SECOND)
    """)

    print("Submitting Flink multi-query streaming job to Flink engine...")
    flink_job = statement_set.execute()
    print("Job submitted successfully!")
    print(f"Flink Job ID: {flink_job.get_job_client().get_job_id()}")
    print("Check the streaming logs in Flink Web UI (http://localhost:8081).")
    
    # Wait for the streaming job to keep running in foreground
    flink_job.wait()

if __name__ == "__main__":
    run_flink_processor()

# Chicago Crime Incidents: Predictive Analytics and Real-Time Stream Processing

This project implements a full end-to-end Big Data analytics and streaming pipeline on Chicago Crime incidents for the course **CIT652: Advanced Big Data Analytics**.

## Team Members
* **[Team Member 1 Name]** - [ID/Role]
* **[Team Member 2 Name]** - [ID/Role]
* **[Team Member 3 Name]** - [ID/Role]
* **[Team Member 4 Name]** - [ID/Role]
* **[Team Member 5 Name]** - [ID/Role]

---

## Project Overview
The Chicago Crime incidents dataset contains records of crime incidents in the City of Chicago from 2001 to the present. This project:
1. **Data Ingestion & Wrangling**: Download 2024 crime data programmatically, clean, and engineer features using **PySpark**.
2. **Exploratory Data Analysis (EDA)**: Generate detailed statistics and visual insights using PySpark aggregations and Plotly.
3. **Classification Modeling**: Train classification models (Logistic Regression, Decision Tree, Random Forest, GBT) in **PySpark MLlib** to predict whether a crime incident will lead to an arrest.
4. **Clustering Analysis**: Apply **K-Means** to group incident patterns and discover district/time crime clusters.
5. **Real-time Streaming**: Simulate live crime incident ingestion into **Apache Kafka** and use **Apache Flink** to compute sliding/tumbling window metrics (crimes per minute, arrests per district).
6. **Dashboard & Visualizations**: Display batch EDA metrics, classification/clustering evaluations, and real-time streaming stats in a **Plotly Dash** app.

---

## Setup & Installation

### Prerequisites
- **Python 3.9, 3.10, or 3.11** (PyFlink works best with these versions)
- **Java 11 or 17** (Required for PySpark and Apache Flink)
- **Docker** (Required for Kafka and Flink streaming containers)

### 1. Install Dependencies
Create a virtual environment and install the required packages:
```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

### 2. Launch Kafka and Flink Services
Start Zookeeper, Kafka, and Apache Flink using Docker Compose:
```bash
docker-compose up -d
```
Verify Flink Web UI is accessible at `http://localhost:8081`.

---

## Running the Pipeline

### Step 1: Download & Prepare Data
Download 2024 crime incident records and perform cleaning/feature engineering:
```bash
# Download 2024 records from Socrata Open Data Portal
python src/part01_data_preparation/download_data.py

# Clean and perform feature engineering
python src/part01_data_preparation/clean_data.py
```

### Step 2: Exploratory Data Analysis
Run the EDA script to compute statistics and generate visual plots:
```bash
python src/part02_eda/eda_analysis.py
```
This saves visual plots to the `outputs/figures/` folder.

### Step 3: Run Machine Learning Models
Train classifiers and clustering models:
```bash
# Classification: predict Arrests
python src/part03_classification/classification_models.py

# Clustering: identify crime behavior groups
python src/part04_clustering/clustering_models.py
```

### Step 4: Live Stream Processing
To run the real-time pipeline:
1. **Download Flink Kafka connector** (needed for Flink to talk to Kafka):
   Ensure Flink's Kafka connector jar (e.g., `flink-sql-connector-kafka-3.0.2-1.18.jar`) is in your environment or will be downloaded automatically.
2. **Start the Consumer / DB Sink**:
   ```bash
   python src/part05_streaming/kafka_consumer.py
   ```
3. **Start the Flink Processor**:
   ```bash
   python src/part05_streaming/flink_processor.py
   ```
4. **Start the Producer** (publishes records in timestamp order):
   ```bash
   python src/part05_streaming/kafka_producer.py
   ```

### Step 5: Start the Dashboard
Launch the Plotly Dash interactive dashboard:
```bash
python src/part06_dashboard/dashboard_app.py
```
Open `http://localhost:8050` in your web browser.

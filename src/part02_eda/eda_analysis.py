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
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go

from config.settings import (
    FEATURED_PARQUET_PATH,
    FIGURES_DIR,
    REPORTS_DIR,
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

def run_eda():
    spark = create_spark_session()
    print("Spark Session created successfully for EDA.")
    
    if not FEATURED_PARQUET_PATH.exists():
        print(f"Error: Featured Parquet file not found at {FEATURED_PARQUET_PATH}")
        print("Please run feature_engineering.py first.")
        sys.exit(1)
        
    print(f"Reading featured data from: {FEATURED_PARQUET_PATH}...")
    df = spark.read.parquet(str(FEATURED_PARQUET_PATH))
    df.cache()  # Cache since we will perform multiple aggregations
    
    total_incidents = df.count()
    print(f"Total Incidents: {total_incidents}")
    
    # Set plotting styles
    sns.set_theme(style="darkgrid")
    plt.rcParams.update({'font.size': 12, 'figure.titlesize': 16})
    
    # --- 1. Crime Distribution ---
    print("Analyzing crime distribution...")
    crime_dist = df.groupBy("primary_type").count().orderBy("count", ascending=False).toPandas()
    crime_dist.to_csv(REPORTS_DIR / "crime_type_distribution.csv", index=False)
    
    # Matplotlib plot
    plt.figure(figsize=(12, 6))
    sns.barplot(data=crime_dist.head(15), x="count", y="primary_type", palette="viridis")
    plt.title("Top 15 Crime Types in Chicago (2024)")
    plt.xlabel("Number of Incidents")
    plt.ylabel("Crime Type")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "crime_types.png", dpi=300)
    plt.close()
    
    # Plotly plot
    fig = px.bar(crime_dist.head(15), x="count", y="primary_type", 
                 orientation='h', title="Top 15 Crime Types in Chicago (2024)",
                 labels={'count': 'Number of Incidents', 'primary_type': 'Crime Type'},
                 color='count', color_continuous_scale='Viridis')
    fig.update_layout(yaxis={'categoryorder':'total ascending'})
    fig.write_html(FIGURES_DIR / "crime_types.html")
    
    # --- 2. Arrest vs Non-Arrest ---
    print("Analyzing arrest rates...")
    arrest_dist = df.groupBy("arrest").count().toPandas()
    arrest_dist['arrest_label'] = arrest_dist['arrest'].map({1: 'Arrested', 0: 'Not Arrested'})
    arrest_dist.to_csv(REPORTS_DIR / "arrest_rates.csv", index=False)
    
    plt.figure(figsize=(6, 6))
    colors = ['#ff9999','#66b3ff']
    plt.pie(arrest_dist['count'], labels=arrest_dist['arrest_label'], autopct='%1.1f%%', 
            startangle=90, colors=colors, shadow=False, explode=(0.05, 0))
    plt.title("Arrest Rate Distribution")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "arrest_pie.png", dpi=300)
    plt.close()
    
    fig = px.pie(arrest_dist, values='count', names='arrest_label', title="Arrest Rate Distribution",
                 color_discrete_sequence=['#ff9999','#66b3ff'])
    fig.write_html(FIGURES_DIR / "arrest_pie.html")

    # --- 3. Domestic vs Non-Domestic by Crime Type ---
    print("Analyzing domestic crime distribution...")
    domestic_dist = df.groupBy("domestic").count().toPandas()
    domestic_dist['domestic_label'] = domestic_dist['domestic'].map({1: 'Domestic', 0: 'Non-Domestic'})
    domestic_dist.to_csv(REPORTS_DIR / "domestic_rates.csv", index=False)
    
    # Stacked bar chart of domestic vs non-domestic for top crime types
    domestic_by_type = df.groupBy("primary_type", "domestic").count().orderBy("count", ascending=False).toPandas()
    domestic_by_type['domestic_label'] = domestic_by_type['domestic'].map({1: 'Domestic', 0: 'Non-Domestic'})
    domestic_by_type.to_csv(REPORTS_DIR / "domestic_by_type.csv", index=False)
    
    pivot_df = domestic_by_type.pivot(index='primary_type', columns='domestic_label', values='count').fillna(0)
    pivot_df['total'] = pivot_df['Domestic'] + pivot_df['Non-Domestic']
    pivot_df = pivot_df.sort_values(by='total', ascending=False).head(10)
    
    plt.figure(figsize=(12, 6))
    pivot_df[['Non-Domestic', 'Domestic']].plot(kind='bar', stacked=True, color=['#4287f5', '#f54275'], ax=plt.gca())
    plt.title("Domestic vs Non-Domestic Crimes by Top 10 Crime Types")
    plt.xlabel("Crime Type")
    plt.ylabel("Number of Incidents")
    plt.xticks(rotation=45, ha='right')
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "domestic_by_type.png", dpi=300)
    plt.close()
    
    # --- 4. Hourly, Day of Week, and Monthly Trends ---
    print("Analyzing time-based crime patterns...")
    hourly_trend = df.groupBy("hour").count().orderBy("hour").toPandas()
    hourly_trend.to_csv(REPORTS_DIR / "hourly_trend.csv", index=False)
    
    plt.figure(figsize=(10, 5))
    sns.lineplot(data=hourly_trend, x="hour", y="count", marker="o", color="blue", linewidth=2.5)
    plt.title("Chicago Crime Incidents by Hour of Day")
    plt.xlabel("Hour of Day (0-23)")
    plt.ylabel("Number of Incidents")
    plt.xticks(range(0, 24))
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "hourly_trend.png", dpi=300)
    plt.close()
    
    # Day of Week
    dow_map = {1: 'Sunday', 2: 'Monday', 3: 'Tuesday', 4: 'Wednesday', 5: 'Thursday', 6: 'Friday', 7: 'Saturday'}
    dow_trend = df.groupBy("day_of_week").count().orderBy("day_of_week").toPandas()
    dow_trend['day_name'] = dow_trend['day_of_week'].map(dow_map)
    dow_trend.to_csv(REPORTS_DIR / "day_of_week_trend.csv", index=False)
    
    plt.figure(figsize=(8, 5))
    sns.barplot(data=dow_trend, x="day_name", y="count", palette="Blues_d")
    plt.title("Chicago Crime Incidents by Day of Week")
    plt.xlabel("Day of Week")
    plt.ylabel("Number of Incidents")
    plt.xticks(rotation=15)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "day_of_week_trend.png", dpi=300)
    plt.close()
    
    # Heatmap: Day of Week vs Hour
    day_hour_df = df.groupBy("day_of_week", "hour").count().toPandas()
    day_hour_df['day_name'] = day_hour_df['day_of_week'].map(dow_map)
    day_hour_pivot = day_hour_df.pivot(index='day_name', columns='hour', values='count').reindex(list(dow_map.values()))
    
    plt.figure(figsize=(14, 6))
    sns.heatmap(day_hour_pivot, cmap="YlOrRd", annot=False, fmt="d", cbar_kws={'label': 'Crime Count'})
    plt.title("Chicago Crime Heatmap: Day of Week vs. Hour of Day")
    plt.xlabel("Hour of Day")
    plt.ylabel("Day of Week")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "day_hour_heatmap.png", dpi=300)
    plt.close()

    # --- 5. District & Location Analysis ---
    print("Analyzing district and block patterns...")
    district_dist = df.groupBy("district").count().orderBy("count", ascending=False).toPandas()
    district_dist.to_csv(REPORTS_DIR / "district_distribution.csv", index=False)
    
    plt.figure(figsize=(10, 5))
    sns.barplot(data=district_dist.head(15), x="district", y="count", palette="magma")
    plt.title("Top 15 Districts by Incident Count")
    plt.xlabel("District Number")
    plt.ylabel("Number of Incidents")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "district_crimes.png", dpi=300)
    plt.close()
    
    # High frequency blocks
    block_dist = df.groupBy("block").count().orderBy("count", ascending=False).toPandas()
    block_dist.to_csv(REPORTS_DIR / "block_distribution.csv", index=False)
    
    plt.figure(figsize=(12, 6))
    sns.barplot(data=block_dist.head(10), x="count", y="block", palette="copper")
    plt.title("Top 10 Redacted Blocks by Crime Volume")
    plt.xlabel("Crime Count")
    plt.ylabel("Block")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "block_crimes.png", dpi=300)
    plt.close()

    print("EDA and Visualizations generated successfully!")
    print(f"Figures saved in: {FIGURES_DIR}")
    print(f"Data reports saved in: {REPORTS_DIR}")
    
    df.unpersist()
    spark.stop()

if __name__ == "__main__":
    run_eda()

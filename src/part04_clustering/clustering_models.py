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
from pyspark.ml import Pipeline
from pyspark.ml.feature import StringIndexer, OneHotEncoder, VectorAssembler, StandardScaler
from pyspark.ml.clustering import KMeans, BisectingKMeans
from pyspark.ml.evaluation import ClusteringEvaluator
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from config.settings import (
    FEATURED_PARQUET_PATH,
    PROCESSED_DATA_DIR,
    MODELS_DIR,
    REPORTS_DIR,
    FIGURES_DIR,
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

def run_clustering():
    spark = create_spark_session()
    print("Spark Session created successfully for Clustering.")
    
    if not FEATURED_PARQUET_PATH.exists():
        print(f"Error: Featured Parquet file not found at {FEATURED_PARQUET_PATH}")
        print("Please run feature_engineering.py first.")
        sys.exit(1)
        
    print(f"Reading featured data from: {FEATURED_PARQUET_PATH}...")
    df = spark.read.parquet(str(FEATURED_PARQUET_PATH))
    
    # Drop rows that have null features in required columns
    df = df.dropna(subset=[
        "primary_type", "arrest", "domestic", "district", "beat", "community_area", 
        "hour", "day_of_week", "is_night"
    ])
    
    df = df.withColumn("community_area_str", F.col("community_area").cast("string"))
    df.cache()
    
    # --- Feature Engineering Pipeline ---
    categorical_cols = ["primary_type", "district", "beat", "community_area_str"]
    
    # String Indexer
    indexers = [
        StringIndexer(inputCol=col, outputCol=f"{col}_indexed", handleInvalid="keep")
        for col in categorical_cols
    ]
    
    # One Hot Encoder
    ohe_inputs = [f"{col}_indexed" for col in categorical_cols]
    ohe_outputs = [f"{col}_ohe" for col in categorical_cols]
    encoder = OneHotEncoder(inputCols=ohe_inputs, outputCols=ohe_outputs)
    
    # Numerical variables for clustering
    numeric_features = ["arrest", "domestic", "hour", "day_of_week", "is_night"]
    
    # Assemble vectors
    assembler = VectorAssembler(inputCols=ohe_outputs + numeric_features, outputCol="features")
    
    # Standardize features (highly recommended for K-means)
    scaler = StandardScaler(inputCol="features", outputCol="scaled_features", withStd=True, withMean=False)
    
    pipeline = Pipeline(stages=indexers + [encoder, assembler, scaler])
    print("Fitting preprocessing pipeline...")
    pipeline_model = pipeline.fit(df)
    processed_df = pipeline_model.transform(df)
    processed_df.cache()
    
    # --- K-Means Hyperparameter Tuning (Elbow Method) ---
    print("\nRunning K-Means parameter tuning (k = 2 to 6)...")
    costs = []
    silhouette_scores = []
    evaluator = ClusteringEvaluator(featuresCol="scaled_features", predictionCol="prediction", metricName="silhouette")
    
    k_range = range(2, 7)
    for k in k_range:
        print(f"Fitting K-Means with k={k}...")
        kmeans = KMeans(featuresCol="scaled_features", predictionCol="prediction", k=k, seed=42)
        model = kmeans.fit(processed_df)
        
        # Calculate cost (inertia)
        cost = model.summary.trainingCost
        costs.append(cost)
        
        # Calculate silhouette score
        predictions = model.transform(processed_df)
        silhouette = evaluator.evaluate(predictions)
        silhouette_scores.append(silhouette)
        print(f"  k={k}: Training Cost = {cost:.2f}, Silhouette Score = {silhouette:.4f}")
        
    # Save elbow data
    elbow_df = pd.DataFrame({
        "k": list(k_range),
        "Inertia": costs,
        "Silhouette": silhouette_scores
    })
    elbow_df.to_csv(REPORTS_DIR / "kmeans_evaluation.csv", index=False)
    
    # Plot Elbow Curve (Inertia)
    plt.figure(figsize=(10, 5))
    plt.plot(k_range, costs, 'bo-', linewidth=2)
    plt.title("K-Means Elbow Plot (Inertia)")
    plt.xlabel("Number of Clusters (k)")
    plt.ylabel("Training Cost / Inertia")
    plt.grid(True)
    plt.savefig(FIGURES_DIR / "kmeans_elbow.png", dpi=300)
    plt.close()
    
    # Plot Silhouette Score Curve
    plt.figure(figsize=(10, 5))
    plt.plot(k_range, silhouette_scores, 'ro-', linewidth=2)
    plt.title("K-Means Silhouette Scores")
    plt.xlabel("Number of Clusters (k)")
    plt.ylabel("Silhouette Score")
    plt.grid(True)
    plt.savefig(FIGURES_DIR / "kmeans_silhouette.png", dpi=300)
    plt.close()

    # --- Train Final K-Means Model ---
    # We will choose k=4 as a good balance of silhouette score and elbow bend
    optimal_k = 4
    print(f"\nTraining final K-Means model with optimal k={optimal_k}...")
    kmeans = KMeans(featuresCol="scaled_features", predictionCol="prediction", k=optimal_k, seed=42)
    final_model = kmeans.fit(processed_df)
    
    # Add predictions
    predictions_df = final_model.transform(processed_df)
    predictions_df.cache()
    
    # Save final clustering model
    final_model.write().overwrite().save(str(MODELS_DIR / "kmeans_model"))
    
    # --- Cluster Profiling ---
    print("\nProfiling K-Means clusters...")
    
    # Total count by cluster
    counts = predictions_df.groupBy("prediction").count().toPandas()
    counts["percentage"] = (counts["count"] / processed_df.count()) * 100
    
    # Averages for numeric columns
    averages = predictions_df.groupBy("prediction").agg(
        F.mean("arrest").alias("avg_arrest_rate"),
        F.mean("domestic").alias("avg_domestic_rate"),
        F.mean("hour").alias("avg_hour"),
        F.mean("is_night").alias("avg_is_night"),
        F.mean("day_of_week").alias("avg_day_of_week")
    ).toPandas()
    
    # Top primary crime types per cluster
    top_crimes = []
    for c in range(optimal_k):
        top_c = predictions_df.filter(F.col("prediction") == c) \
                              .groupBy("primary_type").count() \
                              .orderBy("count", ascending=False).first()
        top_crimes.append({
            "prediction": c,
            "top_crime_type": top_c["primary_type"] if top_c else "NONE",
            "top_crime_count": top_c["count"] if top_c else 0
        })
    top_crimes_df = pd.DataFrame(top_crimes)
    
    # Merge profiles
    profile_df = counts.merge(averages, on="prediction")
    profile_df = profile_df.merge(top_crimes_df, on="prediction")
    profile_df = profile_df.sort_values(by="prediction")
    
    profile_df.to_csv(REPORTS_DIR / "cluster_profiles.csv", index=False)
    print("\nK-Means Cluster Profiles:")
    print(profile_df.to_string(index=False))
    
    # Plot Cluster Sizes
    plt.figure(figsize=(8, 5))
    sns.barplot(data=profile_df, x="prediction", y="count", palette="Set2")
    plt.title("Crime Incidents Distribution across K-Means Clusters")
    plt.xlabel("Cluster ID")
    plt.ylabel("Number of Incidents")
    plt.savefig(FIGURES_DIR / "cluster_distribution.png", dpi=300)
    plt.close()

    # --- Compare with Bisecting K-Means ---
    print("\nRunning Bisecting K-Means as comparison model...")
    bkmeans = BisectingKMeans(featuresCol="scaled_features", predictionCol="prediction", k=optimal_k, seed=42)
    bk_model = bkmeans.fit(processed_df)
    bk_predictions = bk_model.transform(processed_df)
    
    bk_silhouette = evaluator.evaluate(bk_predictions)
    print(f"Bisecting K-Means Silhouette Score (k={optimal_k}): {bk_silhouette:.4f}")
    
    # Save comparative metrics
    comparison_summary = pd.DataFrame({
        "Model": ["K-Means", "Bisecting K-Means"],
        "Silhouette Score": [silhouette_scores[optimal_k-2], bk_silhouette]
    })
    comparison_summary.to_csv(REPORTS_DIR / "clustering_comparison.csv", index=False)
    
    # Save cluster predictions to parquet for dashboard visualization
    predictions_df.select("id", "primary_type", "arrest", "domestic", "hour", "prediction", "latitude", "longitude") \
                  .write.mode("overwrite").parquet(str(PROCESSED_DATA_DIR / f"chicago_crimes_{optimal_k}_clusters.parquet"))
                  
    print("\nClustering completed successfully!")
    df.unpersist()
    processed_df.unpersist()
    predictions_df.unpersist()
    spark.stop()

if __name__ == "__main__":
    run_clustering()

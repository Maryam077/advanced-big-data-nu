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
from pyspark.ml.feature import StringIndexer, OneHotEncoder, VectorAssembler
from pyspark.ml.classification import (
    LogisticRegression, 
    DecisionTreeClassifier, 
    RandomForestClassifier, 
    GBTClassifier
)
from pyspark.ml.evaluation import BinaryClassificationEvaluator, MulticlassClassificationEvaluator
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from config.settings import (
    FEATURED_PARQUET_PATH,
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
        .config("spark.driver.memory", "6g") \
        .config("spark.executor.memory", "6g") \
        .config("spark.sql.session.timeZone", "America/Chicago") \
        .getOrCreate()

def run_classification():
    spark = create_spark_session()
    print("Spark Session created successfully for Classification.")
    
    if not FEATURED_PARQUET_PATH.exists():
        print(f"Error: Featured Parquet file not found at {FEATURED_PARQUET_PATH}")
        print("Please run feature_engineering.py first.")
        sys.exit(1)
        
    print(f"Reading featured data from: {FEATURED_PARQUET_PATH}...")
    df = spark.read.parquet(str(FEATURED_PARQUET_PATH))
    
    # Drop rows that have null features in required columns
    df = df.dropna(subset=[
        "primary_type", "description", "location_description", "fbi_code", 
        "district", "beat", "ward", "community_area", "domestic", 
        "hour", "day_of_week", "month", "is_weekend", "is_night", "arrest"
    ])
    
    # Cast ward and community area to string for categorical indexing
    df = df.withColumn("ward_str", F.col("ward").cast("string")) \
           .withColumn("community_area_str", F.col("community_area").cast("string"))
           
    print("Preparing 90/10 Train/Validation Split...")
    train_df, val_df = df.randomSplit([0.9, 0.1], seed=42)
    train_df.cache()
    val_df.cache()
    
    print(f"Train set size: {train_df.count()}, Validation set size: {val_df.count()}")
    
    # --- Feature Engineering Pipeline ---
    categorical_cols = [
        "primary_type", "description", "location_description", 
        "fbi_code", "district", "beat", "ward_str", "community_area_str"
    ]
    
    # Define String Indexers
    indexers = [
        StringIndexer(inputCol=col, outputCol=f"{col}_indexed", handleInvalid="keep")
        for col in categorical_cols
    ]
    
    # Define OneHotEncoder
    ohe_inputs = [f"{col}_indexed" for col in categorical_cols]
    ohe_outputs = [f"{col}_ohe" for col in categorical_cols]
    encoder = OneHotEncoder(inputCols=ohe_inputs, outputCols=ohe_outputs)
    
    # Numeric features that do not need indexing or encoding
    numeric_features = ["domestic", "hour", "day_of_week", "month", "is_weekend", "is_night"]
    
    # Assemble all features
    assembler_inputs = ohe_outputs + numeric_features
    assembler = VectorAssembler(inputCols=assembler_inputs, outputCol="features")
    
    # Pipeline for preprocessing
    preproc_pipeline = Pipeline(stages=indexers + [encoder, assembler])
    
    print("Fitting preprocessing pipeline...")
    preproc_model = preproc_pipeline.fit(train_df)
    
    # Transform train and validation sets
    train_preproc = preproc_model.transform(train_df)
    val_preproc = preproc_model.transform(val_df)
    
    train_preproc.cache()
    val_preproc.cache()
    
    # Define classifiers
    classifiers = {
        "Logistic Regression": LogisticRegression(featuresCol="features", labelCol="arrest"),
        "Decision Tree": DecisionTreeClassifier(featuresCol="features", labelCol="arrest", maxDepth=10, maxBins=400),
        "Random Forest": RandomForestClassifier(featuresCol="features", labelCol="arrest", numTrees=20, maxDepth=10, maxBins=400),
        "Gradient-Boosted Trees (GBT)": GBTClassifier(featuresCol="features", labelCol="arrest", maxIter=10, maxDepth=5, maxBins=400)
    }
    
    results = []
    
    # Define evaluators
    eval_auc = BinaryClassificationEvaluator(labelCol="arrest", metricName="areaUnderROC")
    eval_acc = MulticlassClassificationEvaluator(labelCol="arrest", metricName="accuracy")
    eval_prec = MulticlassClassificationEvaluator(labelCol="arrest", metricName="weightedPrecision")
    eval_rec = MulticlassClassificationEvaluator(labelCol="arrest", metricName="weightedRecall")
    eval_f1 = MulticlassClassificationEvaluator(labelCol="arrest", metricName="f1")
    
    for name, clf in classifiers.items():
        print(f"\nTraining model: {name}...")
        model = clf.fit(train_preproc)
        
        print(f"Evaluating model: {name} on validation data...")
        predictions = model.transform(val_preproc)
        predictions.cache()
        
        # Calculate metrics
        auc = eval_auc.evaluate(predictions)
        accuracy = eval_acc.evaluate(predictions)
        precision = eval_prec.evaluate(predictions)
        recall = eval_rec.evaluate(predictions)
        f1 = eval_f1.evaluate(predictions)
        
        print(f"{name} Metrics:")
        print(f"  Accuracy:  {accuracy:.4f}")
        print(f"  Precision: {precision:.4f}")
        print(f"  Recall:    {recall:.4f}")
        print(f"  F1-Score:  {f1:.4f}")
        print(f"  ROC-AUC:   {auc:.4f}")
        
        results.append({
            "Model": name,
            "Accuracy": accuracy,
            "Precision": precision,
            "Recall": recall,
            "F1-Score": f1,
            "ROC-AUC": auc
        })
        
        # Save model
        model_save_path = MODELS_DIR / name.lower().replace(" ", "_")
        print(f"Saving model to {model_save_path}...")
        model.write().overwrite().save(str(model_save_path))
        
        # If Random Forest, extract and plot feature importance
        if name == "Random Forest":
            print("Extracting feature importances from Random Forest...")
            importances = model.featureImportances.toArray()
            
            # Map features back to names
            # VectorAssembler input names
            feature_names = []
            
            # Map indexer attributes (approximate mapping based on OHE sizes)
            # Let's get the names from metadata
            attrs = val_preproc.schema["features"].metadata["ml_attr"]["attrs"]
            
            # Binary OHE attributes
            if "binary" in attrs:
                for attr in attrs["binary"]:
                    feature_names.append(attr["name"])
            # Numeric attributes
            if "numeric" in attrs:
                for attr in attrs["numeric"]:
                    feature_names.append(attr["name"])
                    
            # Check length match
            if len(feature_names) == len(importances):
                feat_imp_df = pd.DataFrame({
                    "Feature": feature_names,
                    "Importance": importances
                }).sort_values(by="Importance", ascending=False)
                
                feat_imp_df.to_csv(REPORTS_DIR / "rf_feature_importances.csv", index=False)
                
                # Plot Top 15 features
                plt.figure(figsize=(12, 6))
                sns.barplot(data=feat_imp_df.head(15), x="Importance", y="Feature", palette="viridis")
                plt.title("Top 15 Feature Importances (Random Forest)")
                plt.xlabel("Importance Score")
                plt.ylabel("Feature")
                plt.tight_layout()
                plt.savefig(FIGURES_DIR / "rf_feature_importances.png", dpi=300)
                plt.close()
                
        predictions.unpersist()
        
    # Save validation results summary
    summary_df = pd.DataFrame(results)
    summary_df.to_csv(REPORTS_DIR / "classification_metrics.csv", index=False)
    print("\nClassification summary:")
    print(summary_df.to_string(index=False))
    
    # Save the preprocessing pipeline model
    preproc_save_path = MODELS_DIR / "preprocessing_pipeline"
    print(f"\nSaving preprocessing pipeline model to {preproc_save_path}...")
    preproc_model.write().overwrite().save(str(preproc_save_path))
    
    train_df.unpersist()
    val_df.unpersist()
    train_preproc.unpersist()
    val_preproc.unpersist()
    spark.stop()

if __name__ == "__main__":
    run_classification()

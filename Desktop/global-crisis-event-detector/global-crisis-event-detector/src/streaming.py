from pyspark.sql import SparkSession
from pyspark.sql.functions import from_json, col, udf
from pyspark.sql.types import StructType, StructField, StringType, FloatType, ArrayType
from typing import Dict
from src.config import SPARK_CONFIG, KAFKA_CONFIG
from src.preprocessing import TextPreprocessor
from src.classifier import CrisisEventClassifier

class CrisisEventStream:
    def __init__(self):
        # Initialize Spark session
        self.spark = SparkSession.builder \
            .appName(SPARK_CONFIG['app_name']) \
            .master(SPARK_CONFIG['master']) \
            .getOrCreate()

        # Initialize preprocessor and classifier
        self.preprocessor = TextPreprocessor()
        self.classifier = CrisisEventClassifier()

        # Define schema for incoming messages
        self.schema = StructType([
            StructField("text", StringType(), True),
            StructField("source", StringType(), True),
            StructField("timestamp", StringType(), True)
        ])

    def process_stream(self):
        """
        Process streaming data from Kafka
        """
        # Read from Kafka
        df = self.spark \
            .readStream \
            .format("kafka") \
            .option("kafka.bootstrap.servers", KAFKA_CONFIG['bootstrap_servers']) \
            .option("subscribe", KAFKA_CONFIG['topic']) \
            .load()

        # Parse JSON messages
        parsed_df = df.select(
            from_json(col("value").cast("string"), self.schema).alias("data")
        ).select("data.*")

        # Register UDFs
        preprocess_udf = udf(lambda text: self.preprocessor.preprocess_text(text), 
                           returnType=self.preprocess_schema())
        classify_udf = udf(lambda text: self.classifier.predict(text),
                         returnType=self.classify_schema())

        # Apply transformations
        processed_df = parsed_df \
            .withColumn("preprocessed", preprocess_udf(col("text"))) \
            .withColumn("classification", classify_udf(col("text")))

        # Write output stream
        query = processed_df \
            .writeStream \
            .outputMode("append") \
            .format("console") \
            .option("truncate", False) \
            .start()

        query.awaitTermination()

    def preprocess_schema(self):
        """Schema for preprocessed data"""
        return StructType([
            StructField("cleaned_text", StringType(), True),
            StructField("entities", ArrayType(StructType([
                StructField("text", StringType(), True),
                StructField("label", StringType(), True),
                StructField("start", StringType(), True),
                StructField("end", StringType(), True)
            ])), True),
            StructField("locations", ArrayType(StructType([
                StructField("text", StringType(), True),
                StructField("latitude", FloatType(), True),
                StructField("longitude", FloatType(), True),
                StructField("address", StringType(), True)
            ])), True)
        ])

    def classify_schema(self):
        """Schema for classification results"""
        return StructType([
            StructField("event_type", StringType(), True),
            StructField("confidence", FloatType(), True),
            StructField("probabilities", StructType([
                StructField(event_type, FloatType(), True)
                for event_type in ["earthquake", "flood", "wildfire", "outbreak", "conflict", "other"]
            ]), True)
        ])

    def stop(self):
        """Stop the Spark session"""
        self.spark.stop()
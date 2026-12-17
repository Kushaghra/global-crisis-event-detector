"""Spark Structured Streaming job: Kafka -> micro-batches -> model -> console/parquet.

The model is NOT put inside a Spark UDF (a PyTorch model can't be pickled to
workers that way). Instead foreachBatch hands each micro-batch to the driver,
where the fine-tuned model runs batched inference.

Needs the Kafka connector package, e.g.:
    spark-submit --packages org.apache.spark:spark-sql-kafka-0-10_2.12:3.5.1 run_streaming.py
"""
import os

from src.config import KAFKA_CONFIG, RESULTS_DIR, SPARK_CONFIG
from src.pipeline import CrisisPipeline


class CrisisEventStream:
    def __init__(self, geocode: bool = False):
        from pyspark.sql import SparkSession

        self.spark = (
            SparkSession.builder.appName(SPARK_CONFIG["app_name"])
            .master(SPARK_CONFIG["master"])
            .getOrCreate()
        )
        self.pipeline = CrisisPipeline(geocode=geocode)
        self.out_path = os.path.join(RESULTS_DIR, "stream_events")

    def _handle_batch(self, batch_df, batch_id):
        rows = [r.asDict() for r in batch_df.collect()]
        events = self.pipeline.process_batch(rows)
        if not events:
            return
        out = self.spark.createDataFrame(events)
        out.write.mode("append").parquet(self.out_path)
        print(f"batch {batch_id}: {len(events)} events")
        for e in events[:5]:
            print(f"  {e['event_type']:<10} {e['confidence']:.2f}  {e['humanitarian']}  "
                  f"| {e['text'][:70]}")

    def process_stream(self):
        from pyspark.sql.functions import col, from_json
        from pyspark.sql.types import StringType, StructField, StructType

        schema = StructType([
            StructField("text", StringType()),
            StructField("source", StringType()),
            StructField("timestamp", StringType()),
        ])
        raw = (
            self.spark.readStream.format("kafka")
            .option("kafka.bootstrap.servers", KAFKA_CONFIG["bootstrap_servers"])
            .option("subscribe", KAFKA_CONFIG["topic"])
            .option("startingOffsets", "earliest")
            .load()
        )
        parsed = raw.select(from_json(col("value").cast("string"), schema).alias("d")).select("d.*")
        query = (
            parsed.writeStream.foreachBatch(self._handle_batch)
            .option("checkpointLocation", SPARK_CONFIG["checkpoint_location"])
            .trigger(processingTime="2 seconds")
            .start()
        )
        query.awaitTermination()

    def stop(self):
        self.spark.stop()

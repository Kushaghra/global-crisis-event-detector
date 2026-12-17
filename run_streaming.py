"""Live mode: Kafka -> Spark Structured Streaming -> fine-tuned models.

Local machine only (needs Docker + Java). Steps:
    docker compose up -d                       # start Kafka
    python train.py                            # or copy models/ from Colab
    spark-submit --packages org.apache.spark:spark-sql-kafka-0-10_2.12:3.5.1 run_streaming.py
    python producer.py                         # in a second terminal
"""
from src.streaming import CrisisEventStream


def main():
    stream = CrisisEventStream(geocode=False)
    try:
        stream.process_stream()
    except KeyboardInterrupt:
        print("Stopping...")
    finally:
        stream.stop()


if __name__ == "__main__":
    main()

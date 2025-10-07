import threading
from src.data_ingestion import NewsConsumer
from src.streaming import CrisisEventStream
from src.visualization import CrisisEventDashboard

def run_kafka_consumer():
    """Run the Kafka consumer"""
    consumer = NewsConsumer()
    try:
        for message in consumer.consume_messages():
            if message:
                print(f"Received message: {message}")
    except KeyboardInterrupt:
        consumer.close()

def run_streaming_pipeline():
    """Run the Spark Streaming pipeline"""
    stream = CrisisEventStream()
    try:
        stream.process_stream()
    except KeyboardInterrupt:
        stream.stop()

def run_dashboard():
    """Run the visualization dashboard"""
    dashboard = CrisisEventDashboard()
    dashboard.run()

def main():
    """Main entry point"""
    try:
        # Start Kafka consumer in a separate thread
        consumer_thread = threading.Thread(target=run_kafka_consumer)
        consumer_thread.start()

        # Start Spark Streaming pipeline in a separate thread
        streaming_thread = threading.Thread(target=run_streaming_pipeline)
        streaming_thread.start()

        # Run dashboard in the main thread
        run_dashboard()

    except KeyboardInterrupt:
        print("\nShutting down...")
    except Exception as e:
        print(f"Error: {e}")

if __name__ == "__main__":
    main()
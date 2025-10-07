import json
import time
from src.data_ingestion import NewsProducer, NewsConsumer
from src.preprocessing import TextPreprocessor
from src.classifier import CrisisEventClassifier
from src.visualization import CrisisEventDashboard
import threading

def load_sample_data():
    with open('data/sample_events.json', 'r') as f:
        return json.load(f)

def run_producer(sample_data):
    producer = NewsProducer()
    print("Starting producer...")
    
    for event in sample_data:
        producer.send_message(event)
        print(f"Sent event: {event['text'][:50]}...")
        time.sleep(2)  # Delay between messages
    
    producer.close()
    print("Producer finished.")

def run_consumer():
    consumer = NewsConsumer()
    preprocessor = TextPreprocessor()
    classifier = CrisisEventClassifier()
    dashboard = CrisisEventDashboard()
    
    print("Starting consumer...")
    try:
        for message in consumer.consume_messages():
            if message:
                # Preprocess
                processed = preprocessor.preprocess_text(message['text'])
                
                # Classify
                classification = classifier.predict(processed['cleaned_text'])
                
                # Create structured event
                event = {
                    'timestamp': message['timestamp'],
                    'text': message['text'],
                    'source': message['source'],
                    'event_type': classification['event_type'],
                    'confidence': classification['confidence'],
                    'locations': processed['locations']
                }
                
                # Update dashboard
                dashboard.update_events([event])
                
                print(f"\nProcessed event:")
                print(f"Type: {event['event_type']}")
                print(f"Confidence: {event['confidence']:.2%}")
                print(f"Locations: {[loc['text'] for loc in event['locations']]}")
                
    except KeyboardInterrupt:
        print("\nStopping consumer...")
    finally:
        consumer.close()

def main():
    # Load sample data
    sample_data = load_sample_data()
    
    # Start consumer thread
    consumer_thread = threading.Thread(target=run_consumer)
    consumer_thread.daemon = True
    consumer_thread.start()
    
    # Give consumer time to initialize
    time.sleep(2)
    
    # Run producer
    run_producer(sample_data)
    
    # Wait for processing to complete
    time.sleep(5)

if __name__ == "__main__":
    main()
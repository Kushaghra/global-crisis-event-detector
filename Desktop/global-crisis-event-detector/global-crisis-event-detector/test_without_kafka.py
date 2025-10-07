import json
import time
from src.preprocessing import TextPreprocessor
from src.classifier import CrisisEventClassifier
from src.visualization import CrisisEventDashboard

def load_sample_data():
    with open('data/sample_events.json', 'r') as f:
        return json.load(f)

def main():
    # Initialize components
    preprocessor = TextPreprocessor()
    classifier = CrisisEventClassifier()
    dashboard = CrisisEventDashboard()
    
    # Load sample data
    print("Loading sample data...")
    sample_data = load_sample_data()
    
    print("Processing events...")
    events = []
    for message in sample_data:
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
        
        events.append(event)
        
        print(f"\nProcessed event:")
        print(f"Type: {event['event_type']}")
        print(f"Confidence: {event['confidence']:.2%}")
        print(f"Locations: {[loc['text'] for loc in event['locations']]}")
        
    # Update dashboard with all events
    dashboard.update_events(events)
    
    print("\nStarting dashboard...")
    dashboard.run()

if __name__ == "__main__":
    main()

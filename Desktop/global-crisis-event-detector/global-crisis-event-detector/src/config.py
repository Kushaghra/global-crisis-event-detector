from typing import Dict
from dotenv import load_dotenv
import os

# Load environment variables
load_dotenv()

# Kafka Configuration
KAFKA_CONFIG = {
    'bootstrap_servers': os.getenv('KAFKA_BOOTSTRAP_SERVERS', 'localhost:9092'),
    'topic': os.getenv('KAFKA_TOPIC', 'crisis-events'),
    'group_id': os.getenv('KAFKA_GROUP_ID', 'crisis-detector-group')
}

# Spark Configuration
SPARK_CONFIG = {
    'app_name': 'CrisisEventDetector',
    'master': 'local[*]',
    'checkpoint_location': './checkpoints'
}

# Model Configuration
MODEL_CONFIG = {
    'bert_model_name': 'distilbert-base-uncased',  # or your fine-tuned model path
    'max_length': 512,
    'batch_size': 16
}

# Event Types
EVENT_TYPES = [
    'earthquake',
    'flood',
    'wildfire',
    'outbreak',
    'conflict',
    'other'
]

# Paths
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(PROJECT_ROOT, 'data')
MODEL_DIR = os.path.join(PROJECT_ROOT, 'models')
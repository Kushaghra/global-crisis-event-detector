"""Central configuration."""
import os

try:
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:  # python-dotenv is optional
    pass

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(PROJECT_ROOT, "data")
MODEL_DIR = os.path.join(PROJECT_ROOT, "models")
RESULTS_DIR = os.path.join(PROJECT_ROOT, "results")

KAFKA_CONFIG = {
    "bootstrap_servers": os.getenv("KAFKA_BOOTSTRAP_SERVERS", "localhost:9092"),
    "topic": os.getenv("KAFKA_TOPIC", "crisis-events"),
    "group_id": os.getenv("KAFKA_GROUP_ID", "crisis-detector-group"),
}

SPARK_CONFIG = {
    "app_name": "CrisisEventDetector",
    "master": "local[*]",
    "checkpoint_location": os.path.join(PROJECT_ROOT, "checkpoints"),
}

MODEL_CONFIG = {
    "base_model": "distilbert-base-uncased",
    "max_length": 64,  # tweets are short; 64 tokens covers almost all of them
    "batch_size": 64,
}

# HumAID event types (Hugging Face config name -> our label).
EVENT_TYPE_CONFIGS = {
    "earthquake": "earthquake",
    "fire": "wildfire",
    "flood": "flood",
    "hurricane": "hurricane",
}
EVENT_TYPES = sorted(EVENT_TYPE_CONFIGS.values())

# The two classification tasks the project trains.
TASKS = {
    "event_type": "What kind of disaster is the tweet about?",
    "humanitarian": "What humanitarian information does the tweet carry?",
}

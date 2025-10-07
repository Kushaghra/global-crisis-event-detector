from kafka import KafkaProducer, KafkaConsumer
import json
from typing import Dict, Iterator
from src.config import KAFKA_CONFIG

class NewsProducer:
    def __init__(self, config: Dict = None):
        self.config = config or KAFKA_CONFIG
        self.producer = KafkaProducer(
            bootstrap_servers=self.config['bootstrap_servers'],
            value_serializer=lambda x: json.dumps(x).encode('utf-8')
        )

    def send_message(self, message: Dict) -> None:
        """Send a message to the Kafka topic"""
        try:
            self.producer.send(self.config['topic'], value=message)
            self.producer.flush()
        except Exception as e:
            print(f"Error sending message to Kafka: {e}")

    def close(self) -> None:
        """Close the producer connection"""
        self.producer.close()

class NewsConsumer:
    def __init__(self, config: Dict = None):
        self.config = config or KAFKA_CONFIG
        self.consumer = KafkaConsumer(
            self.config['topic'],
            bootstrap_servers=self.config['bootstrap_servers'],
            group_id=self.config['group_id'],
            value_deserializer=lambda x: json.loads(x.decode('utf-8')),
            auto_offset_reset='latest'
        )

    def consume_messages(self) -> Iterator[Dict]:
        """Consume messages from the Kafka topic"""
        try:
            for message in self.consumer:
                yield message.value
        except Exception as e:
            print(f"Error consuming message from Kafka: {e}")
            yield None

    def close(self) -> None:
        """Close the consumer connection"""
        self.consumer.close()
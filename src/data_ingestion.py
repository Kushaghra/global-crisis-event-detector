"""Kafka producer/consumer for the live pipeline (run Kafka with docker compose)."""
import json
from typing import Dict, Iterator

from src.config import KAFKA_CONFIG


class NewsProducer:
    def __init__(self, config: Dict = None):
        from kafka import KafkaProducer

        self.config = config or KAFKA_CONFIG
        self.producer = KafkaProducer(
            bootstrap_servers=self.config["bootstrap_servers"],
            value_serializer=lambda x: json.dumps(x).encode("utf-8"),
        )

    def send_message(self, message: Dict) -> None:
        self.producer.send(self.config["topic"], value=message)

    def flush(self) -> None:
        self.producer.flush()

    def close(self) -> None:
        self.producer.flush()
        self.producer.close()


class NewsConsumer:
    def __init__(self, config: Dict = None, offset: str = "earliest"):
        from kafka import KafkaConsumer

        self.config = config or KAFKA_CONFIG
        self.consumer = KafkaConsumer(
            self.config["topic"],
            bootstrap_servers=self.config["bootstrap_servers"],
            group_id=self.config["group_id"],
            value_deserializer=lambda x: json.loads(x.decode("utf-8")),
            auto_offset_reset=offset,
        )

    def consume_batches(self, max_records: int = 64, timeout_ms: int = 1000) -> Iterator[list]:
        """Yield lists of messages (micro-batches) so the model can run batched."""
        while True:
            polled = self.consumer.poll(timeout_ms=timeout_ms, max_records=max_records)
            batch = [rec.value for recs in polled.values() for rec in recs]
            if batch:
                yield batch

    def close(self) -> None:
        self.consumer.close()

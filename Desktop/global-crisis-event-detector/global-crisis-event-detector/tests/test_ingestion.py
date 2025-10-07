import pytest
from src.data_ingestion import NewsProducer, NewsConsumer
from src.config import KAFKA_CONFIG

def test_producer_initialization():
    producer = NewsProducer(KAFKA_CONFIG)
    assert producer is not None
    producer.close()

def test_consumer_initialization():
    consumer = NewsConsumer(KAFKA_CONFIG)
    assert consumer is not None
    consumer.close()

def test_message_sending():
    producer = NewsProducer(KAFKA_CONFIG)
    test_message = {
        "text": "Test message",
        "source": "test",
        "timestamp": "2025-09-29T12:00:00Z"
    }
    
    # Should not raise any exception
    producer.send_message(test_message)
    producer.close()

def test_message_consuming():
    consumer = NewsConsumer(KAFKA_CONFIG)
    messages = consumer.consume_messages()
    assert hasattr(messages, '__iter__')
    consumer.close()
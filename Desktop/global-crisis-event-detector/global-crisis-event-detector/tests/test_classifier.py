import pytest
from src.classifier import CrisisEventClassifier
from src.config import EVENT_TYPES

@pytest.fixture
def classifier():
    return CrisisEventClassifier()

def test_classifier_initialization(classifier):
    assert classifier is not None
    assert classifier.model is not None
    assert classifier.tokenizer is not None

def test_single_prediction(classifier):
    text = "A magnitude 7.2 earthquake struck the coastal region, causing widespread damage."
    result = classifier.predict(text)
    
    assert isinstance(result, dict)
    assert "event_type" in result
    assert "confidence" in result
    assert "probabilities" in result
    assert result["event_type"] in EVENT_TYPES
    assert 0 <= result["confidence"] <= 1

def test_batch_prediction(classifier):
    texts = [
        "A magnitude 7.2 earthquake struck the coastal region.",
        "Widespread flooding has displaced thousands of residents.",
        "Military conflict escalates in the border region."
    ]
    
    results = classifier.batch_predict(texts)
    
    assert isinstance(results, list)
    assert len(results) == len(texts)
    
    for result in results:
        assert isinstance(result, dict)
        assert "event_type" in result
        assert "confidence" in result
        assert result["event_type"] in EVENT_TYPES
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from typing import Dict, List, Tuple
from src.config import MODEL_CONFIG, EVENT_TYPES

class CrisisEventClassifier:
    def __init__(self, model_name: str = None):
        self.model_name = model_name or MODEL_CONFIG['bert_model_name']
        self.max_length = MODEL_CONFIG['max_length']
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # Load tokenizer and model
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(
            self.model_name,
            num_labels=len(EVENT_TYPES)
        ).to(self.device)

    def predict(self, text: str) -> Dict:
        """
        Predict the crisis event type and confidence score
        """
        # Prepare input
        inputs = self.tokenizer(
            text,
            truncation=True,
            padding=True,
            max_length=self.max_length,
            return_tensors="pt"
        ).to(self.device)

        # Make prediction
        with torch.no_grad():
            outputs = self.model(**inputs)
            probabilities = torch.nn.functional.softmax(outputs.logits, dim=1)
            prediction = torch.argmax(probabilities, dim=1)
            confidence = torch.max(probabilities)

        return {
            "event_type": EVENT_TYPES[prediction.item()],
            "confidence": confidence.item(),
            "probabilities": {
                event_type: prob.item()
                for event_type, prob in zip(EVENT_TYPES, probabilities[0])
            }
        }

    def batch_predict(self, texts: List[str]) -> List[Dict]:
        """
        Predict crisis event types for a batch of texts
        """
        # Prepare input
        inputs = self.tokenizer(
            texts,
            truncation=True,
            padding=True,
            max_length=self.max_length,
            return_tensors="pt"
        ).to(self.device)

        # Make predictions
        with torch.no_grad():
            outputs = self.model(**inputs)
            probabilities = torch.nn.functional.softmax(outputs.logits, dim=1)
            predictions = torch.argmax(probabilities, dim=1)
            confidences = torch.max(probabilities, dim=1).values

        return [
            {
                "event_type": EVENT_TYPES[pred.item()],
                "confidence": conf.item(),
                "probabilities": {
                    event_type: prob.item()
                    for event_type, prob in zip(EVENT_TYPES, probs)
                }
            }
            for pred, conf, probs in zip(predictions, confidences, probabilities)
        ]

    def save_model(self, path: str) -> None:
        """Save the model and tokenizer"""
        self.model.save_pretrained(path)
        self.tokenizer.save_pretrained(path)

    def load_model(self, path: str) -> None:
        """Load the model and tokenizer"""
        self.model = AutoModelForSequenceClassification.from_pretrained(path).to(self.device)
        self.tokenizer = AutoTokenizer.from_pretrained(path)
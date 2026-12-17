"""Inference wrapper around a fine-tuned DistilBERT classifier."""
import json
import os
from typing import Dict, List

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from src.config import MODEL_CONFIG


class CrisisEventClassifier:
    """Loads a model saved by train.py (never an untrained head)."""

    def __init__(self, model_dir: str, max_length: int = MODEL_CONFIG["max_length"]):
        if not os.path.exists(os.path.join(model_dir, "config.json")):
            raise FileNotFoundError(
                f"No trained model in '{model_dir}'. Run `python train.py` first."
            )
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer = AutoTokenizer.from_pretrained(model_dir)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_dir).to(self.device)
        self.model.eval()
        self.labels = [self.model.config.id2label[i] for i in range(self.model.config.num_labels)]
        self.max_length = max_length

    @torch.no_grad()
    def batch_predict(self, texts: List[str], batch_size: int = 128) -> List[Dict]:
        results = []
        for i in range(0, len(texts), batch_size):
            enc = self.tokenizer(
                texts[i : i + batch_size],
                truncation=True,
                padding=True,
                max_length=self.max_length,
                return_tensors="pt",
            ).to(self.device)
            with torch.autocast(device_type=self.device.type, enabled=self.device.type == "cuda"):
                logits = self.model(**enc).logits
            probs = torch.softmax(logits.float(), dim=-1).cpu()
            conf, pred = probs.max(dim=-1)
            for p, c, row in zip(pred.tolist(), conf.tolist(), probs.tolist()):
                results.append(
                    {
                        "label": self.labels[p],
                        "confidence": c,
                        "probabilities": dict(zip(self.labels, row)),
                    }
                )
        return results

    def predict(self, text: str) -> Dict:
        return self.batch_predict([text])[0]


def save_label_map(model_dir: str, labels: List[str]) -> None:
    with open(os.path.join(model_dir, "labels.json"), "w") as f:
        json.dump(labels, f, indent=2)

"""The processing step every streaming backend shares: one micro-batch in, events out."""
import os
from typing import Dict, List

from src.classifier import CrisisEventClassifier
from src.config import MODEL_DIR
from src.preprocessing import TextPreprocessor, clean_text


class CrisisPipeline:
    def __init__(self, model_dir: str = MODEL_DIR, geocode: bool = True, use_ner: bool = True):
        self.event_clf = CrisisEventClassifier(os.path.join(model_dir, "event_type"))
        hum_dir = os.path.join(model_dir, "humanitarian")
        self.hum_clf = CrisisEventClassifier(hum_dir) if os.path.exists(hum_dir) else None
        self.pre = TextPreprocessor(geocode=geocode) if use_ner else None

    def process_batch(self, messages: List[Dict]) -> List[Dict]:
        """messages: [{'text', 'source', 'timestamp'}, ...] -> enriched events."""
        if not messages:
            return []
        texts = [clean_text(m["text"]) for m in messages]
        events = self.event_clf.batch_predict(texts)
        hums = self.hum_clf.batch_predict(texts) if self.hum_clf else [None] * len(texts)
        out = []
        for msg, text, ev, hum in zip(messages, texts, events, hums):
            locs = self.pre.extract_locations(text) if self.pre else []
            first = next((l for l in locs if l["latitude"] is not None), None)
            out.append(
                {
                    "timestamp": msg.get("timestamp"),
                    "source": msg.get("source"),
                    "text": msg["text"],
                    "event_type": ev["label"],
                    "confidence": round(ev["confidence"], 4),
                    "humanitarian": hum["label"] if hum else None,
                    "locations": ", ".join(l["text"] for l in locs),
                    "latitude": first["latitude"] if first else None,
                    "longitude": first["longitude"] if first else None,
                }
            )
        return out

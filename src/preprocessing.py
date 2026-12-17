"""Text cleaning, named-entity extraction and (optional) geocoding."""
import re
from functools import lru_cache
from typing import Dict, List

URL_RE = re.compile(r"https?://\S+|www\.\S+")
MENTION_RE = re.compile(r"@\w+")
SPACE_RE = re.compile(r"\s+")


def clean_text(text: str) -> str:
    """Remove URLs, @mentions and 'RT', keep hashtag words, collapse spaces."""
    text = URL_RE.sub(" ", text)
    text = MENTION_RE.sub(" ", text)
    text = re.sub(r"^RT\b", " ", text.strip())
    text = text.replace("#", "")
    return SPACE_RE.sub(" ", text).strip()


class TextPreprocessor:
    """spaCy NER for places; geocoding via OpenStreetMap is optional and cached."""

    def __init__(self, geocode: bool = True):
        import spacy

        self.nlp = spacy.load("en_core_web_sm", disable=["lemmatizer"])
        self.geocoder = None
        if geocode:
            from geopy.geocoders import Nominatim
            from geopy.extra.rate_limiter import RateLimiter

            nominatim = Nominatim(user_agent="crisis_event_detector_demo", timeout=5)
            # Nominatim's usage policy allows at most 1 request per second.
            self._geocode = RateLimiter(nominatim.geocode, min_delay_seconds=1.0,
                                        swallow_exceptions=True)
            self.geocoder = nominatim

    @lru_cache(maxsize=2048)
    def _lookup(self, place: str):
        if self.geocoder is None:
            return None
        loc = self._geocode(place)
        if loc is None:
            return None
        return (loc.latitude, loc.longitude, loc.address)

    def extract_locations(self, text: str) -> List[Dict]:
        doc = self.nlp(text)
        seen, locations = set(), []
        for ent in doc.ents:
            if ent.label_ in ("GPE", "LOC") and ent.text.lower() not in seen:
                seen.add(ent.text.lower())
                hit = self._lookup(ent.text)
                loc = {"text": ent.text, "latitude": None, "longitude": None, "address": None}
                if hit:
                    loc["latitude"], loc["longitude"], loc["address"] = hit
                locations.append(loc)
        return locations

    def preprocess_text(self, text: str) -> Dict:
        cleaned = clean_text(text)
        return {"cleaned_text": cleaned, "locations": self.extract_locations(cleaned)}

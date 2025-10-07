import spacy
from typing import Dict, List, Tuple
from geopy.geocoders import Nominatim
from geopy.exc import GeocoderTimedOut

class TextPreprocessor:
    def __init__(self):
        # Load English language model
        self.nlp = spacy.load("en_core_web_sm")
        self.geocoder = Nominatim(user_agent="crisis_detector")

    def preprocess_text(self, text: str) -> Dict:
        """Preprocess text and extract relevant information"""
        doc = self.nlp(text)
        
        # Basic text cleaning
        cleaned_text = " ".join([token.text for token in doc if not token.is_space])
        
        # Extract named entities
        entities = self._extract_entities(doc)
        
        # Extract locations
        locations = self._extract_locations(doc)
        
        return {
            "cleaned_text": cleaned_text,
            "entities": entities,
            "locations": locations
        }

    def _extract_entities(self, doc) -> List[Dict]:
        """Extract named entities from the document"""
        entities = []
        for ent in doc.ents:
            entities.append({
                "text": ent.text,
                "label": ent.label_,
                "start": ent.start_char,
                "end": ent.end_char
            })
        return entities

    def _extract_locations(self, doc) -> List[Dict]:
        """Extract and geocode location entities"""
        locations = []
        for ent in doc.ents:
            if ent.label_ in ["GPE", "LOC"]:
                try:
                    location = self.geocoder.geocode(ent.text)
                    if location:
                        locations.append({
                            "text": ent.text,
                            "latitude": location.latitude,
                            "longitude": location.longitude,
                            "address": location.address
                        })
                except GeocoderTimedOut:
                    print(f"Geocoding timed out for location: {ent.text}")
                except Exception as e:
                    print(f"Error geocoding location {ent.text}: {e}")
        
        return locations

    def extract_keywords(self, text: str) -> List[str]:
        """Extract important keywords from text"""
        doc = self.nlp(text)
        keywords = []
        
        for token in doc:
            if (token.is_alpha and not token.is_stop and 
                (token.pos_ in ["NOUN", "PROPN", "VERB"])):
                keywords.append(token.lemma_)
        
        return keywords
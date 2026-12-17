"""Simple baselines the fine-tuned model is compared against."""
import re

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

KEYWORDS = {
    "earthquake": ["earthquake", "quake", "tremor", "magnitude", "seismic", "aftershock"],
    "wildfire": ["wildfire", "fire", "blaze", "burn", "smoke", "firefight", "acres"],
    "flood": ["flood", "rain", "monsoon", "waterlog", "inundat", "submerge"],
    "hurricane": ["hurricane", "storm", "cyclone", "typhoon", "landfall", "winds"],
}


def keyword_predict(texts, default: str = "hurricane"):
    """Rule-based event typing: the event whose keywords appear most often."""
    preds = []
    for t in texts:
        t = t.lower()
        counts = {e: sum(len(re.findall(k, t)) for k in kws) for e, kws in KEYWORDS.items()}
        best = max(counts, key=counts.get)
        preds.append(best if counts[best] > 0 else default)
    return preds


def tfidf_logreg(train_texts, train_labels):
    """Classic strong text baseline: TF-IDF n-grams + logistic regression."""
    model = make_pipeline(
        TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True, max_features=200_000),
        LogisticRegression(max_iter=2000, C=4.0),
    )
    model.fit(train_texts, train_labels)
    return model

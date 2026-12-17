"""Fast unit tests: no Kafka, no GPU, no model download needed."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.baselines import keyword_predict, tfidf_logreg  # noqa: E402
from src.config import EVENT_TYPES  # noqa: E402
from src.preprocessing import clean_text  # noqa: E402
from src.visualization import make_distribution, make_map, save_report, to_frame  # noqa: E402


def test_clean_text_removes_urls_mentions_rt():
    t = "RT @user Huge #earthquake hits Ecuador https://t.co/abc"
    assert clean_text(t) == "Huge earthquake hits Ecuador"


def test_keyword_baseline():
    preds = keyword_predict([
        "Magnitude 7.8 quake hits Ecuador",
        "Wildfire smoke over California",
        "Kerala floods: rescue boats needed",
        "Hurricane Harvey makes landfall",
        "thinking of everyone affected",
    ])
    assert preds[:4] == ["earthquake", "wildfire", "flood", "hurricane"]
    assert all(p in EVENT_TYPES for p in preds)


def test_tfidf_baseline_learns():
    texts = ["earthquake shaking buildings", "earthquake magnitude six",
             "flood water rising", "flood rescue boats"] * 5
    labels = ["earthquake", "earthquake", "flood", "flood"] * 5
    model = tfidf_logreg(texts, labels)
    assert model.predict(["earthquake shaking"])[0] == "earthquake"


def test_visualization_handles_empty_and_missing_coords(tmp_path):
    empty = to_frame([])
    make_map(empty)
    events = [
        {"event_type": "flood", "confidence": 0.9, "humanitarian": "rescue",
         "latitude": 10.0, "longitude": 76.0, "text": "a"},
        {"event_type": "wildfire", "confidence": 0.8, "text": "b"},
    ]
    df = to_frame(events)
    make_map(df)
    make_distribution(df)
    out = tmp_path / "report.html"
    save_report(events, str(out))
    assert out.read_text().startswith("<html>")

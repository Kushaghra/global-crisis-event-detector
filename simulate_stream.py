"""Replay real tweets through the full pipeline in micro-batches, no Kafka needed.

This is the same per-batch code the Kafka/Spark job runs (src/pipeline.py),
so it is the quickest way to see the whole system working in Colab.

    python simulate_stream.py --n 300 --batch 32
Writes results/stream_events.csv and results/crisis_report.html (map + charts).
"""
import argparse
import json
import os
import time
from datetime import datetime, timedelta, timezone

import pandas as pd

from src.config import DATA_DIR, RESULTS_DIR
from src.pipeline import CrisisPipeline
from src.visualization import save_report


def load_messages(n: int):
    """Held-out HumAID test tweets + the hand-written sample news events."""
    from src.data import load_humaid

    test = load_humaid()["test"].sample(n=n, random_state=7)
    now = datetime.now(timezone.utc)
    msgs = [
        {"text": t, "source": "twitter_replay",
         "timestamp": (now + timedelta(seconds=i)).isoformat(), "true_event_type": e}
        for i, (t, e) in enumerate(zip(test["text"], test["event_type"]))
    ]
    with open(os.path.join(DATA_DIR, "sample_events.json")) as f:
        msgs += json.load(f)
    return msgs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=300, help="tweets to replay")
    ap.add_argument("--batch", type=int, default=32, help="micro-batch size")
    ap.add_argument("--no_geocode", action="store_true", help="skip OpenStreetMap lookups")
    args = ap.parse_args()
    os.makedirs(RESULTS_DIR, exist_ok=True)

    messages = load_messages(args.n)
    pipe = CrisisPipeline(geocode=not args.no_geocode)

    events, model_secs = [], 0.0
    t_start = time.time()
    for i in range(0, len(messages), args.batch):
        batch = messages[i : i + args.batch]
        t0 = time.time()
        out = pipe.process_batch(batch)
        dt = time.time() - t0
        model_secs += dt
        for m, e in zip(batch, out):
            e["true_event_type"] = m.get("true_event_type")
        events.extend(out)
        print(f"batch {i // args.batch + 1}: {len(out)} events in {dt:.2f}s | "
              f"e.g. {out[0]['event_type']} / {out[0]['humanitarian']}")
    total = time.time() - t_start

    df = pd.DataFrame(events)
    df.to_csv(os.path.join(RESULTS_DIR, "stream_events.csv"), index=False)
    save_report(events, os.path.join(RESULTS_DIR, "crisis_report.html"))

    labeled = df.dropna(subset=["true_event_type"])
    acc = (labeled["event_type"] == labeled["true_event_type"]).mean()
    located = df["latitude"].notna().mean()
    print(f"\nProcessed {len(df)} messages in {total:.1f}s "
          f"({len(df) / total:.1f} msg/s end-to-end incl. NER"
          f"{'' if args.no_geocode else ' + geocoding'})")
    print(f"Event-type accuracy on replayed tweets: {acc:.3f}")
    print(f"Messages with a geolocated place: {located:.1%}")
    print("Saved results/stream_events.csv and results/crisis_report.html")


if __name__ == "__main__":
    main()

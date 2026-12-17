"""Send the sample events (and optionally HumAID test tweets) to Kafka."""
import argparse
import json
import os
import time
from datetime import datetime, timezone

from src.config import DATA_DIR
from src.data_ingestion import NewsProducer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tweets", type=int, default=0, help="also send N HumAID test tweets")
    ap.add_argument("--delay", type=float, default=0.2, help="seconds between messages")
    args = ap.parse_args()

    with open(os.path.join(DATA_DIR, "sample_events.json")) as f:
        messages = json.load(f)
    if args.tweets:
        from src.data import load_humaid

        test = load_humaid()["test"].head(args.tweets)
        messages += [{"text": t, "source": "twitter_replay",
                      "timestamp": datetime.now(timezone.utc).isoformat()} for t in test["text"]]

    producer = NewsProducer()
    for m in messages:
        producer.send_message(m)
        print(f"sent: {m['text'][:70]}")
        time.sleep(args.delay)
    producer.close()


if __name__ == "__main__":
    main()

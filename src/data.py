"""Load the HumAID crisis-tweet dataset.

HumAID (Alam et al., ICWSM 2021): ~77K human-labeled tweets from 19 real
disasters (2016-2019). The Hugging Face copy QCRI/HumAID-event-type is split by
event type (earthquake, fire, flood, hurricane); each tweet also carries one of
the humanitarian categories (e.g. infrastructure damage, rescue effort).

We build two labels per tweet:
  * event_type    - from which config the tweet came from
  * humanitarian  - the annotated class_label
"""
import pandas as pd
from datasets import load_dataset

from src.config import EVENT_TYPE_CONFIGS

DATASET = "QCRI/HumAID-event-type"
SPLITS = ["train", "dev", "test"]


def load_humaid() -> dict:
    """Return {'train': df, 'dev': df, 'test': df} with text/event_type/humanitarian."""
    frames = {s: [] for s in SPLITS}
    for config, event_type in EVENT_TYPE_CONFIGS.items():
        ds = load_dataset(DATASET, config)
        for split in SPLITS:
            df = ds[split].to_pandas()[["tweet_text", "class_label"]]
            df = df.rename(columns={"tweet_text": "text", "class_label": "humanitarian"})
            df["event_type"] = event_type
            frames[split].append(df)
    out = {}
    for split in SPLITS:
        df = pd.concat(frames[split], ignore_index=True)
        df = df.dropna(subset=["text"])
        df["text"] = df["text"].astype(str)
        out[split] = df.sample(frac=1.0, random_state=42).reset_index(drop=True)
    return out


def label_list(train_df: pd.DataFrame, task: str) -> list:
    """Stable, sorted list of labels seen in training."""
    return sorted(train_df[task].unique().tolist())

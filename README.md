# Real-Time Global Crisis Event Detector

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Kushaghra/global-crisis-event-detector/blob/main/notebooks/colab_run.ipynb)

Detects disasters in a live stream of posts. For every message it predicts **what kind of
disaster** it is about, **what humanitarian information** it carries (damage, casualties,
rescue needs, and so on) and **where** it is happening, then puts the events on a map.

* **Models:** DistilBERT **fine-tuned** on real, human-labeled crisis tweets (two classifiers)
* **Streaming:** Kafka → Spark Structured Streaming (`foreachBatch`) → batched GPU inference
* **Location:** spaCy NER for place names + OpenStreetMap geocoding (cached, rate-limited)
* **Output:** live Dash dashboard locally, or a self-contained HTML map report in Colab

## Data

[HumAID](https://crisisnlp.qcri.org/humaid_dataset) (Alam et al., ICWSM 2021), via
[`QCRI/HumAID-event-type`](https://huggingface.co/datasets/QCRI/HumAID-event-type): human-annotated
tweets from 19 real disasters (2016–2019), with the official train/dev/test splits.

| Task | Classes |
|---|---|
| `event_type` | earthquake, flood, hurricane, wildfire |
| `humanitarian` | the HumAID humanitarian categories (infrastructure damage, injured or dead people, rescue and donation efforts, ...) |

## Results

Official HumAID splits: 53,531 train / 7,793 dev / **15,160 test** tweets. DistilBERT fine-tuned for
3 epochs (AdamW, lr 5e-5, linear warmup, fp16) on one T4 GPU, about 5 minutes per task.

**Disaster type (4 classes)**

| Method | Accuracy | Macro-F1 |
|---|---|---|
| Keyword rules | 0.858 | 0.848 |
| TF-IDF + LogReg | 0.971 | 0.966 |
| **Fine-tuned DistilBERT** | **0.980** | **0.976** |

**Humanitarian category (10 classes)**

| Method | Accuracy | Macro-F1 |
|---|---|---|
| TF-IDF + LogReg | 0.748 | 0.720 |
| **Fine-tuned DistilBERT** | **0.776** | **0.752** |

* Inference speed: about **1,950 tweets/s** on a T4 (batched, fp16).
* Streaming replay of 300 held-out tweets: 96.7% disaster-type accuracy, and 57% of messages geolocated
  through spaCy NER + OpenStreetMap.
* Per-class scores: [`results/event_type_report.txt`](results/event_type_report.txt),
  [`results/humanitarian_report.txt`](results/humanitarian_report.txt). The hardest humanitarian classes are
  *requests or urgent needs* and *other relevant information* (F1 ≈ 0.57).

**Limitation:** the event-type model only knows the four HumAID disaster types, so out-of-domain news
(a disease outbreak, armed conflict) is forced into one of them, often with high confidence. Adding an
"other / non-disaster" class and out-of-distribution detection is the next step.

## Run it

**Colab (training + simulated stream):** click the badge, set Runtime → T4 GPU, and run the cells in order.

```bash
pip install -r requirements.txt
python -m spacy download en_core_web_sm
python train.py                 # fine-tune both classifiers, write results/
python simulate_stream.py       # replay real tweets in micro-batches -> results/crisis_report.html
python -m pytest -q tests       # unit tests (no Kafka or GPU needed)
```

**Live mode (local machine, needs Docker + Java):**

```bash
pip install -r requirements-streaming.txt
docker compose up -d            # Kafka on localhost:9092
spark-submit --packages org.apache.spark:spark-sql-kafka-0-10_2.12:3.5.1 run_streaming.py
python producer.py --tweets 200 # second terminal: send messages into Kafka
```

## Project structure

```
src/data.py            HumAID loading (event type + humanitarian labels)
src/baselines.py       Keyword rules and TF-IDF + logistic regression
train.py               Fine-tunes DistilBERT (AdamW, linear warmup, fp16), evaluates, saves models/
src/classifier.py      Batched inference with a fine-tuned model
src/preprocessing.py   Tweet cleaning, spaCy NER, cached geocoding
src/pipeline.py        One micro-batch in -> enriched events out (shared by all modes)
simulate_stream.py     Stream replay without Kafka (Colab-friendly)
src/data_ingestion.py  Kafka producer/consumer
src/streaming.py       Spark Structured Streaming job (foreachBatch)
src/visualization.py   HTML report + live Dash dashboard
producer.py, run_streaming.py, docker-compose.yml   Live mode
tests/                 Unit tests
```

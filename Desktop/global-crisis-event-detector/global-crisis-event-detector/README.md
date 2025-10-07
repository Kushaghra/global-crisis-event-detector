# Global Crisis Event Detector

Real-time crisis event detection system using Apache Kafka, Spark Structured Streaming, and BERT-based classification.

## Features

- Real-time ingestion of news/social media streams using Apache Kafka
- Text preprocessing and NLP using spaCy
- Crisis event classification using BERT
- Geolocation extraction from text
- Real-time visualization dashboard
- Modular and extensible architecture

## Prerequisites

- Python 3.8+
- Apache Kafka
- Apache Spark
- CUDA-compatible GPU (optional, for faster model inference)

## Installation

1. Clone the repository:
```bash
git clone https://github.com/yourusername/global-crisis-event-detector.git
cd global-crisis-event-detector
```

2. Create and activate a virtual environment:
```bash
python -m venv .venv
source .venv/bin/activate  # Linux/Mac
# OR
.venv\Scripts\activate  # Windows
```

3. Install dependencies:
```bash
pip install -r requirements.txt
```

4. Download spaCy model:
```bash
python -m spacy download en_core_web_sm
```

## Configuration

1. Create a `.env` file in the project root with your configuration:
```env
KAFKA_BOOTSTRAP_SERVERS=localhost:9092
KAFKA_TOPIC=crisis-events
KAFKA_GROUP_ID=crisis-detector-group
```

2. Adjust configuration in `src/config.py` as needed.

## Usage

1. Start Kafka server (follow Apache Kafka documentation)

2. Run the streaming pipeline:
```bash
python run_streaming.py
```

3. Access the dashboard at `http://localhost:8050`

## Project Structure

```
global-crisis-event-detector/
│── data/                  # Sample news/Twitter JSON feeds
│── notebooks/             # Jupyter notebooks for prototyping
│── src/                   # Source code
│   ├── config.py         # Configuration
│   ├── data_ingestion.py # Kafka producer & consumer
│   ├── preprocessing.py  # Text preprocessing
│   ├── classifier.py     # BERT classification
│   ├── streaming.py      # Spark Streaming pipeline
│   └── visualization.py  # Dashboard
│── tests/                # Unit tests
└── requirements.txt      # Dependencies
```

## Development

1. Run tests:
```bash
pytest tests/
```

2. Format code:
```bash
black src/ tests/
```

## Contributing

1. Fork the repository
2. Create a feature branch
3. Commit your changes
4. Push to the branch
5. Create a Pull Request

## License

This project is licensed under the MIT License - see the LICENSE file for details.

## Acknowledgments

- HuggingFace Transformers
- Apache Kafka
- Apache Spark
- spaCy
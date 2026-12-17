Base model: `distilbert-base-uncased`. Test-set sizes: 15160 tweets.


### event_type (4 classes)

| Method | Accuracy | Macro-F1 | Weighted-F1 |
|---|---|---|---|
| Keyword rules | 0.858 | 0.848 | 0.862 |
| TF-IDF + LogReg | 0.971 | 0.966 | 0.971 |
| Fine-tuned DistilBERT | 0.980 | 0.976 | 0.980 |

Inference: 1965 tweets/s; training time 4.9 min.

### humanitarian (10 classes)

| Method | Accuracy | Macro-F1 | Weighted-F1 |
|---|---|---|---|
| TF-IDF + LogReg | 0.748 | 0.720 | 0.745 |
| Fine-tuned DistilBERT | 0.776 | 0.752 | 0.771 |

Inference: 1908 tweets/s; training time 5.0 min.

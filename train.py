"""Fine-tune DistilBERT on HumAID and compare with baselines.

Usage (Colab, T4 GPU):
    python train.py                 # both tasks
    python train.py --tasks event_type --epochs 2

For each task this writes:
    models/<task>/          fine-tuned model + tokenizer
    results/metrics.json    all scores
    results/results_table.md
    results/<task>_report.txt   per-class precision/recall/F1
"""
import argparse
import json
import os
import random
import shutil
import time

import numpy as np
import torch
from sklearn.metrics import accuracy_score, classification_report, f1_score
from torch.utils.data import DataLoader
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    get_linear_schedule_with_warmup,
)

from src.baselines import keyword_predict, tfidf_logreg
from src.classifier import CrisisEventClassifier, save_label_map
from src.config import MODEL_CONFIG, MODEL_DIR, RESULTS_DIR
from src.data import label_list, load_humaid


def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def scores(y_true, y_pred):
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "macro_f1": f1_score(y_true, y_pred, average="macro"),
        "weighted_f1": f1_score(y_true, y_pred, average="weighted"),
    }


def make_loader(texts, labels, tokenizer, max_length, batch_size, shuffle):
    def collate(batch):
        t, y = zip(*batch)
        enc = tokenizer(list(t), truncation=True, padding=True, max_length=max_length,
                        return_tensors="pt")
        enc["labels"] = torch.tensor(y)
        return enc

    return DataLoader(list(zip(texts, labels)), batch_size=batch_size, shuffle=shuffle,
                      collate_fn=collate)


def fine_tune(task, data, labels, args, device):
    label2id = {l: i for i, l in enumerate(labels)}
    tokenizer = AutoTokenizer.from_pretrained(args.base_model)
    model = AutoModelForSequenceClassification.from_pretrained(
        args.base_model,
        num_labels=len(labels),
        id2label={i: l for l, i in label2id.items()},
        label2id=label2id,
        ignore_mismatched_sizes=True,  # fresh classification head for our labels
    ).to(device)

    train_y = [label2id[l] for l in data["train"][task]]
    loader = make_loader(data["train"]["text"].tolist(), train_y, tokenizer,
                         args.max_length, args.batch_size, shuffle=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    total_steps = len(loader) * args.epochs
    scheduler = get_linear_schedule_with_warmup(optimizer, int(0.06 * total_steps), total_steps)
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    out_dir = os.path.join(MODEL_DIR, task)
    best_f1, t0 = -1.0, time.time()
    for epoch in range(args.epochs):
        model.train()
        running = 0.0
        for step, batch in enumerate(loader):
            batch = {k: v.to(device) for k, v in batch.items()}
            with torch.autocast(device_type=device.type, enabled=use_amp):
                loss = model(**batch).loss
            optimizer.zero_grad()
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            running += loss.item()
            if (step + 1) % 100 == 0:
                print(f"  [{task}] epoch {epoch + 1} step {step + 1}/{len(loader)} "
                      f"loss {running / 100:.4f}")
                running = 0.0

        # Validate on dev; keep the best epoch.
        model.save_pretrained(out_dir + "_tmp")
        tokenizer.save_pretrained(out_dir + "_tmp")
        clf = CrisisEventClassifier(out_dir + "_tmp", max_length=args.max_length)
        dev_pred = [r["label"] for r in clf.batch_predict(data["dev"]["text"].tolist())]
        dev_f1 = f1_score(data["dev"][task], dev_pred, average="macro")
        print(f"  [{task}] epoch {epoch + 1}: dev macro-F1 = {dev_f1:.4f}")
        if dev_f1 > best_f1:
            best_f1 = dev_f1
            model.save_pretrained(out_dir)
            tokenizer.save_pretrained(out_dir)
            save_label_map(out_dir, labels)
        del clf

    shutil.rmtree(out_dir + "_tmp", ignore_errors=True)
    train_minutes = (time.time() - t0) / 60
    return out_dir, best_f1, train_minutes


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", nargs="+", default=["event_type", "humanitarian"])
    ap.add_argument("--base_model", default=MODEL_CONFIG["base_model"])
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--batch_size", type=int, default=MODEL_CONFIG["batch_size"])
    ap.add_argument("--max_length", type=int, default=MODEL_CONFIG["max_length"])
    args = ap.parse_args()

    set_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    os.makedirs(RESULTS_DIR, exist_ok=True)

    print("Loading HumAID...")
    data = load_humaid()
    sizes = {s: len(df) for s, df in data.items()}
    print(f"Sizes: {sizes}")

    metrics_path = os.path.join(RESULTS_DIR, "metrics.json")
    all_metrics = json.load(open(metrics_path)) if os.path.exists(metrics_path) else {}
    all_metrics["dataset_sizes"] = sizes
    all_metrics["base_model"] = args.base_model

    test_texts = data["test"]["text"].tolist()
    for task in args.tasks:
        print(f"\n=== Task: {task} ===")
        labels = label_list(data["train"], task)
        y_test = data["test"][task].tolist()
        task_metrics = {"num_labels": len(labels), "labels": labels}

        if task == "event_type":
            task_metrics["Keyword rules"] = scores(y_test, keyword_predict(test_texts))

        print("Training TF-IDF + logistic regression baseline...")
        lr_model = tfidf_logreg(data["train"]["text"].tolist(), data["train"][task].tolist())
        task_metrics["TF-IDF + LogReg"] = scores(y_test, lr_model.predict(test_texts))

        print("Fine-tuning DistilBERT...")
        model_dir, dev_f1, minutes = fine_tune(task, data, labels, args, device)
        clf = CrisisEventClassifier(model_dir, max_length=args.max_length)

        # Throughput: classify the full test set and time it.
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.time()
        preds = [r["label"] for r in clf.batch_predict(test_texts)]
        if device.type == "cuda":
            torch.cuda.synchronize()
        secs = time.time() - t0

        bert = scores(y_test, preds)
        bert.update({"dev_macro_f1": dev_f1, "train_minutes": minutes,
                     "tweets_per_second": len(test_texts) / secs})
        task_metrics["Fine-tuned DistilBERT"] = bert
        all_metrics[task] = task_metrics

        with open(os.path.join(RESULTS_DIR, f"{task}_report.txt"), "w") as f:
            f.write(classification_report(y_test, preds, digits=3))
        print(classification_report(y_test, preds, digits=3))

    with open(metrics_path, "w") as f:
        json.dump(all_metrics, f, indent=2)

    lines = [f"Base model: `{args.base_model}`. Test-set sizes: {sizes['test']} tweets.\n"]
    for task in ["event_type", "humanitarian"]:
        if task not in all_metrics:
            continue
        tm = all_metrics[task]
        lines.append(f"\n### {task} ({tm['num_labels']} classes)\n")
        lines.append("| Method | Accuracy | Macro-F1 | Weighted-F1 |")
        lines.append("|---|---|---|---|")
        for name in ["Keyword rules", "TF-IDF + LogReg", "Fine-tuned DistilBERT"]:
            if name in tm:
                m = tm[name]
                lines.append(f"| {name} | {m['accuracy']:.3f} | {m['macro_f1']:.3f} | "
                             f"{m['weighted_f1']:.3f} |")
        b = tm["Fine-tuned DistilBERT"]
        lines.append(f"\nInference: {b['tweets_per_second']:.0f} tweets/s; "
                     f"training time {b['train_minutes']:.1f} min.")
    table = "\n".join(lines)
    with open(os.path.join(RESULTS_DIR, "results_table.md"), "w") as f:
        f.write(table + "\n")
    print("\n" + table)


if __name__ == "__main__":
    main()

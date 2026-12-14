import json
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, f1_score
from torch.utils.data import DataLoader, Dataset
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    get_linear_schedule_with_warmup,
)

from utils import load_config, load_polemo, parse_args, save_predictions


class SentimentDataset(Dataset):
    def __init__(self, texts, label_ids, tokenizer, max_length):
        self.encodings = tokenizer(
            list(texts),
            truncation=True,
            max_length=max_length,
        )
        self.label_ids = list(label_ids)

    def __len__(self):
        return len(self.label_ids)

    def __getitem__(self, idx):
        item = {key: val[idx] for key, val in self.encodings.items()}
        item["labels"] = self.label_ids[idx]
        return item


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def predict_probabilities(model, data_loader, device, use_fp16):
    model.eval()
    all_probs = []
    total_loss = 0.0

    with torch.no_grad():
        for batch in data_loader:
            labels = batch["labels"].to(device)
            inputs = {k: v.to(device) for k, v in batch.items() if k != "labels"}
            with torch.amp.autocast("cuda", enabled=use_fp16):
                outputs = model(**inputs, labels=labels)
            total_loss += float(outputs.loss.item()) * len(labels)
            probs = torch.softmax(outputs.logits.float(), dim=-1)
            all_probs.append(probs.cpu().numpy())

    probs_array = np.vstack(all_probs)
    avg_loss = total_loss / len(data_loader.dataset)
    return probs_array, avg_loss


def benchmark_inference(model, tokenizer, texts, max_length, eval_batch_size, device, use_fp16, inf_cfg, model_name):
    collator = DataCollatorWithPadding(tokenizer)
    dummy_labels = [0] * len(texts)

    def run_once():
        dataset = SentimentDataset(texts, dummy_labels, tokenizer, max_length)
        loader = DataLoader(dataset, batch_size=eval_batch_size, shuffle=False, collate_fn=collator)
        model.eval()
        with torch.no_grad():
            for batch in loader:
                inputs = {k: v.to(device) for k, v in batch.items() if k != "labels"}
                with torch.amp.autocast("cuda", enabled=use_fp16):
                    logits = model(**inputs).logits
                _ = torch.softmax(logits.float(), dim=-1)

    for _ in range(inf_cfg["warmup_runs"]):
        run_once()

    durations = []
    for _ in range(inf_cfg["timing_repeats"]):
        if device.type == "cuda":
            torch.cuda.synchronize()
        start_time = time.perf_counter()
        run_once()
        if device.type == "cuda":
            torch.cuda.synchronize()
        durations.append(time.perf_counter() - start_time)

    mean_seconds = float(np.mean(durations))
    return {
        "model_name": model_name,
        "n_examples": len(texts),
        "hardware": inf_cfg["hardware"] if device.type == "cuda" else "cpu",
        "mean_total_seconds": mean_seconds,
        "seconds_per_1000": (mean_seconds / len(texts)) * inf_cfg["scale_per_n"],
    }


def main():
    args = parse_args("Fine-tune HerBERT on PolEmo 2.0.").parse_args()
    cfg = load_config(args.config, args.overrides)
    data_cfg = load_config(cfg["data_config"])

    set_seed(int(cfg["seed"]))
    train_cfg = cfg["training"]
    class_names = data_cfg["class_names"]
    label_to_id = {name: idx for idx, name in enumerate(class_names)}
    id_to_label = {idx: name for idx, name in enumerate(class_names)}

    splits = load_polemo(data_cfg)
    train_df, val_df, test_df = splits["train"], splits["val"], splits["test"]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_fp16 = bool(train_cfg["fp16"]) and device.type == "cuda"
    print(f"Using device: {device} (fp16={use_fp16})")

    tokenizer = AutoTokenizer.from_pretrained(cfg["pretrained_model"])
    collator = DataCollatorWithPadding(tokenizer)

    train_dataset = SentimentDataset(
        train_df["text"], [label_to_id[y] for y in train_df["label"]], tokenizer, train_cfg["max_length"]
    )
    val_dataset = SentimentDataset(
        val_df["text"], [label_to_id[y] for y in val_df["label"]], tokenizer, train_cfg["max_length"]
    )
    test_dataset = SentimentDataset(
        test_df["text"], [label_to_id[y] for y in test_df["label"]], tokenizer, train_cfg["max_length"]
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=train_cfg["batch_size"],
        shuffle=True,
        num_workers=train_cfg["num_workers"],
        collate_fn=collator,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=train_cfg["eval_batch_size"],
        shuffle=False,
        num_workers=train_cfg["num_workers"],
        collate_fn=collator,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=train_cfg["eval_batch_size"],
        shuffle=False,
        num_workers=train_cfg["num_workers"],
        collate_fn=collator,
    )

    model = AutoModelForSequenceClassification.from_pretrained(
        cfg["pretrained_model"],
        num_labels=len(class_names),
        id2label=id_to_label,
        label2id=label_to_id,
    ).to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(train_cfg["learning_rate"]),
        weight_decay=float(train_cfg["weight_decay"]),
    )
    total_steps = len(train_loader) * int(train_cfg["epochs"])
    warmup_steps = int(total_steps * float(train_cfg["warmup_ratio"]))
    scheduler = get_linear_schedule_with_warmup(optimizer, warmup_steps, total_steps)
    scaler = torch.amp.GradScaler("cuda", enabled=use_fp16)

    checkpoint_dir = Path(cfg["outputs"]["checkpoint_dir"])
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    selection_metric = train_cfg["selection_metric"]
    best_val_score = -1.0
    history = []

    for epoch in range(1, int(train_cfg["epochs"]) + 1):
        model.train()
        train_loss = 0.0

        for batch in train_loader:
            optimizer.zero_grad()
            labels = batch["labels"].to(device)
            inputs = {k: v.to(device) for k, v in batch.items() if k != "labels"}

            with torch.amp.autocast("cuda", enabled=use_fp16):
                loss = model(**inputs, labels=labels).loss

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), float(train_cfg["max_grad_norm"]))
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()

            train_loss += float(loss.item()) * len(labels)

        avg_train_loss = train_loss / len(train_dataset)
        val_probs, avg_val_loss = predict_probabilities(model, val_loader, device, use_fp16)
        val_preds = [id_to_label[int(i)] for i in val_probs.argmax(axis=1)]
        val_acc = float(accuracy_score(val_df["label"], val_preds))
        val_macro_f1 = float(f1_score(val_df["label"], val_preds, average="macro"))

        print(
            f"Epoch {epoch}/{train_cfg['epochs']} | "
            f"train_loss={avg_train_loss:.4f} | val_loss={avg_val_loss:.4f} | "
            f"val_acc={val_acc:.4f} | val_f1={val_macro_f1:.4f}",
            flush=True,
        )

        history.append(
            {
                "epoch": epoch,
                "train_loss": avg_train_loss,
                "val_loss": avg_val_loss,
                "val_accuracy": val_acc,
                "val_macro_f1": val_macro_f1,
            }
        )

        score = val_acc if selection_metric == "accuracy" else val_macro_f1
        if score > best_val_score:
            best_val_score = score
            model.save_pretrained(checkpoint_dir)
            tokenizer.save_pretrained(checkpoint_dir)

    history_path = Path(cfg["outputs"]["history_path"])
    history_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(history).to_csv(history_path, index=False)

    best_model = AutoModelForSequenceClassification.from_pretrained(checkpoint_dir).to(device)
    pred_dir = Path(cfg["outputs"]["predictions_dir"])
    model_classes = [id_to_label[i] for i in range(len(class_names))]

    val_probs, _ = predict_probabilities(best_model, val_loader, device, use_fp16)
    save_predictions(val_df, val_probs, model_classes, class_names, pred_dir / "val.jsonl")

    test_probs, _ = predict_probabilities(best_model, test_loader, device, use_fp16)
    save_predictions(test_df, test_probs, model_classes, class_names, pred_dir / "test.jsonl")

    timing = benchmark_inference(
        model=best_model,
        tokenizer=tokenizer,
        texts=test_df["text"].tolist(),
        max_length=train_cfg["max_length"],
        eval_batch_size=train_cfg["eval_batch_size"],
        device=device,
        use_fp16=use_fp16,
        inf_cfg=cfg["inference"],
        model_name=cfg["model_name"],
    )
    (pred_dir / "test_timing.json").write_text(json.dumps(timing, indent=2), encoding="utf-8")
    print(f"Best {selection_metric}={best_val_score:.4f}. Saved predictions to {pred_dir / 'test.jsonl'}")


if __name__ == "__main__":
    main()

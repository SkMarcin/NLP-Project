import json
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score, log_loss

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from utils import load_config, parse_args


def compute_ece(y_true_idx, probs, n_bins):
    confs = probs.max(axis=1)
    accs = (probs.argmax(axis=1) == y_true_idx).astype(float)
    edges = np.linspace(0.0, 1.0, n_bins + 1)

    ece = 0.0
    bins = []
    for i in range(n_bins):
        lo, hi = float(edges[i]), float(edges[i + 1])
        mask = (confs >= lo) & (confs <= hi) if i == 0 else (confs > lo) & (confs <= hi)
        cnt = int(mask.sum())
        avg_conf = float(confs[mask].mean()) if cnt else 0.0
        avg_acc = float(accs[mask].mean()) if cnt else 0.0
        if cnt:
            ece += (cnt / len(y_true_idx)) * abs(avg_acc - avg_conf)
        bins.append({"lo": lo, "hi": hi, "count": cnt, "conf": avg_conf, "acc": avg_acc})
    return float(ece), bins


def save_plots(cm, ece_bins, ece, class_names, model_name, plot_dir, dpi, ext):
    plot_dir = Path(plot_dir)
    plot_dir.mkdir(parents=True, exist_ok=True)

    # Confusion matrix
    row_sums = cm.sum(axis=1, keepdims=True)
    cm_norm = np.divide(cm, row_sums, out=np.zeros_like(cm, dtype=float), where=row_sums != 0)
    labels = np.array([[f"{cm[r, c]}\n({cm_norm[r, c]*100:.1f}%)" for c in range(cm.shape[1])] for r in range(cm.shape[0])])

    fig, ax = plt.subplots(figsize=(6.4, 5.2))
    sns.heatmap(cm_norm, annot=labels, fmt="", cmap="Blues", vmin=0, vmax=1,
                xticklabels=class_names, yticklabels=class_names, ax=ax)
    ax.set_xlabel("Klasa przewidziana")
    ax.set_ylabel("Klasa rzeczywista")
    ax.set_title(f"Macierz pomyłek – {model_name}")
    fig.tight_layout()
    fig.savefig(plot_dir / f"{model_name}_confusion_matrix.{ext}", dpi=dpi)
    plt.close(fig)

    # Reliability diagram
    centers = [(b["lo"] + b["hi"]) / 2 for b in ece_bins]
    width = 1.0 / len(ece_bins)
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(6.4, 5.6), gridspec_kw={"height_ratios": [3, 1]}, sharex=True)
    ax1.plot([0, 1], [0, 1], "--", color="gray", label="Idealna kalibracja")
    ax1.bar(centers, [b["acc"] for b in ece_bins], width=width * 0.9, edgecolor="black", color="#2b6cb0", label="Trafność")
    ax1.set_ylabel("Trafność (accuracy)")
    ax1.set_ylim(0, 1.05)
    ax1.set_title(f"Kalibracja – {model_name} (ECE = {ece:.4f})")
    ax1.legend(loc="upper left")
    ax1.grid(alpha=0.25)

    ax2.bar(centers, [b["count"] for b in ece_bins], width=width * 0.9, color="#718096", edgecolor="black")
    ax2.set_xlabel("Pewność predykcji")
    ax2.set_ylabel("Liczba prób")
    ax2.set_xlim(0, 1)
    ax2.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(plot_dir / f"{model_name}_reliability.{ext}", dpi=dpi)
    plt.close(fig)


def evaluate_predictions(pred_path, eval_cfg, model_name, timing_path=None):
    class_names = eval_cfg["class_names"]
    rows = [json.loads(line) for line in Path(pred_path).read_text(encoding="utf-8").splitlines() if line.strip()]
    y_true = [r["y_true"] for r in rows]
    y_pred = [r["y_pred"] for r in rows]
    probs = np.array([[r["probs"][c] for c in class_names] for r in rows], dtype=float)
    y_idx = np.array([class_names.index(y) for y in y_true])

    ece, ece_bins = compute_ece(y_idx, probs, int(eval_cfg["ece_bins"]))
    one_hot = np.eye(len(class_names))[y_idx]
    brier = float(np.mean(np.sum((probs - one_hot) ** 2, axis=1)))
    cm = confusion_matrix(y_true, y_pred, labels=class_names)
    report = classification_report(y_true, y_pred, labels=class_names, output_dict=True, zero_division=0)

    metrics = {
        "model_name": model_name,
        "n_examples": len(rows),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, labels=class_names, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_true, y_pred, labels=class_names, average="weighted", zero_division=0)),
        "log_loss": float(log_loss(y_idx, np.clip(probs, 1e-15, 1.0), labels=list(range(len(class_names))))),
        "brier_score": brier,
        "ece": ece,
        "ece_bins": ece_bins,
        "confusion_matrix": cm.tolist(),
        "per_class": {c: report[c] for c in class_names},
    }

    if timing_path and Path(timing_path).exists():
        t = json.loads(Path(timing_path).read_text(encoding="utf-8"))
        hw = str(t.get("hardware", "cpu")).lower()
        rate = float(eval_cfg["cost"]["gpu_hourly_rate"] if hw == "gpu" else eval_cfg["cost"]["cpu_hourly_rate"])
        sec_1k = float(t["seconds_per_1000"])
        metrics["timing_and_cost"] = {
            "hardware": hw,
            "seconds_per_1000": sec_1k,
            "estimated_cost_per_1000": (sec_1k / 3600.0) * rate,
            "currency": eval_cfg["cost"]["currency"],
        }

    return metrics


def main():
    parser = parse_args("Evaluate model predictions.")
    parser.add_argument("--predictions", required=True, help="Path to predictions JSONL.")
    parser.add_argument("--name", required=True, help="Model name.")
    parser.add_argument("--timing", default=None, help="Optional timing JSON path.")
    args = parser.parse_args()

    cfg = load_config(args.config, args.overrides)
    metrics = evaluate_predictions(args.predictions, cfg, args.name, args.timing)

    metrics_dir = Path(cfg["outputs"]["metrics_dir"])
    metrics_dir.mkdir(parents=True, exist_ok=True)
    (metrics_dir / f"{args.name}_metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    save_plots(
        np.array(metrics["confusion_matrix"]),
        metrics["ece_bins"],
        metrics["ece"],
        cfg["class_names"],
        args.name,
        cfg["plots"]["output_dir"],
        int(cfg["plots"]["dpi"]),
        cfg["plots"]["format"],
    )

    csv_path = Path(cfg["outputs"]["comparison_csv"])
    summary = pd.read_csv(csv_path).set_index("model_name").to_dict("index") if csv_path.exists() else {}
    tc = metrics.get("timing_and_cost", {})
    summary[args.name] = {
        "n_examples": metrics["n_examples"],
        "accuracy": round(metrics["accuracy"], 4),
        "macro_f1": round(metrics["macro_f1"], 4),
        "ece": round(metrics["ece"], 4),
        "brier_score": round(metrics["brier_score"], 4),
        "seconds_per_1000": tc.get("seconds_per_1000"),
        "estimated_cost_per_1000": tc.get("estimated_cost_per_1000"),
    }
    pd.DataFrame.from_dict(summary, orient="index").reset_index(names="model_name").to_csv(csv_path, index=False)

    print(json.dumps({k: metrics[k] for k in ["model_name", "accuracy", "macro_f1", "ece", "brier_score"] if k in metrics}, indent=2))


if __name__ == "__main__":
    main()

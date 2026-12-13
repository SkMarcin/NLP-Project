import itertools
import json
import re
import string
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.pipeline import Pipeline

from utils import load_config, load_polemo, parse_args, save_predictions

URL_RE = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
WS_RE = re.compile(r"\s+")
PUNCT_TABLE = str.maketrans("", "", string.punctuation + "„”«»–—…")


def clean_texts(texts, prep_cfg):
    out = []
    for t in texts:
        s = str(t)
        if prep_cfg.get("strip_urls"):
            s = URL_RE.sub(" ", s)
        if prep_cfg.get("lowercase"):
            s = s.lower()
        if prep_cfg.get("strip_punctuation"):
            s = s.translate(PUNCT_TABLE)
        if prep_cfg.get("collapse_whitespace", True):
            s = WS_RE.sub(" ", s).strip()
        out.append(s)
    return out


def main():
    args = parse_args("Train and tune TF-IDF + Logistic Regression baseline.").parse_args()
    cfg = load_config(args.config, args.overrides)
    data_cfg = load_config(cfg["data_config"])

    splits = load_polemo(data_cfg)
    train_df, val_df, test_df = splits["train"], splits["val"], splits["test"]
    class_names = data_cfg["class_names"]

    prep_cfg = cfg["preprocessing"]
    train_texts = clean_texts(train_df["text"], prep_cfg)
    val_texts = clean_texts(val_df["text"], prep_cfg)
    test_texts = clean_texts(test_df["text"], prep_cfg)

    grid = cfg["tuning"]["param_grid"]
    keys = list(grid.keys())
    trials = [dict(zip(keys, vals)) for vals in itertools.product(*(grid[k] for k in keys))]
    metric = cfg["tuning"]["selection_metric"]

    vec_cache = {}
    results = []
    best = {"score": -1.0, "vec": None, "clf": None, "params": None}

    for i, params in enumerate(trials, 1):
        vec_key = (tuple(params["ngram_range"]), params["min_df"], params["max_features"])
        if vec_key not in vec_cache:
            vec = TfidfVectorizer(
                analyzer=cfg["tfidf"]["analyzer"],
                sublinear_tf=cfg["tfidf"]["sublinear_tf"],
                ngram_range=tuple(params["ngram_range"]),
                min_df=params["min_df"],
                max_features=params["max_features"],
            )
            vec_cache[vec_key] = (vec, vec.fit_transform(train_texts), vec.transform(val_texts))
        vec, x_train, x_val = vec_cache[vec_key]

        clf = LogisticRegression(
            C=params["C"],
            class_weight=params["class_weight"],
            solver=cfg["logreg"]["solver"],
            max_iter=cfg["logreg"]["max_iter"],
            tol=cfg["logreg"]["tol"],
            random_state=cfg["logreg"]["random_state"],
        )
        clf.fit(x_train, train_df["label"])

        val_preds = clf.predict(x_val)
        val_acc = float(accuracy_score(val_df["label"], val_preds))
        val_f1 = float(f1_score(val_df["label"], val_preds, average="macro"))
        print(f"[{i}/{len(trials)}] {params} -> val_acc={val_acc:.4f}, val_f1={val_f1:.4f}", flush=True)

        results.append({**params, "val_accuracy": val_acc, "val_macro_f1": val_f1})
        score = val_acc if metric == "accuracy" else val_f1
        if score > best["score"]:
            best = {"score": score, "vec": vec, "clf": clf, "params": params}

    pipeline = Pipeline([("tfidf", best["vec"]), ("logreg", best["clf"])])

    tuning_path = Path(cfg["outputs"]["tuning_results_path"])
    tuning_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(results).sort_values(f"val_{metric}", ascending=False).to_csv(tuning_path, index=False)

    model_path = Path(cfg["outputs"]["model_path"])
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"pipeline": pipeline, "best_params": best["params"]}, model_path)

    pred_dir = Path(cfg["outputs"]["predictions_dir"])
    save_predictions(val_df, pipeline.predict_proba(val_texts), pipeline.classes_, class_names, pred_dir / "val.jsonl")
    save_predictions(test_df, pipeline.predict_proba(test_texts), pipeline.classes_, class_names, pred_dir / "test.jsonl")

    inf = cfg["inference"]
    raw_test = test_df["text"].tolist()
    for _ in range(inf["warmup_runs"]):
        pipeline.predict_proba(clean_texts(raw_test, prep_cfg))

    times = []
    for _ in range(inf["timing_repeats"]):
        t0 = time.perf_counter()
        pipeline.predict_proba(clean_texts(raw_test, prep_cfg))
        times.append(time.perf_counter() - t0)

    mean_s = float(np.mean(times))
    timing = {
        "model_name": cfg["model_name"],
        "n_examples": len(raw_test),
        "hardware": inf["hardware"],
        "mean_total_seconds": mean_s,
        "seconds_per_1000": (mean_s / len(raw_test)) * inf["scale_per_n"],
    }
    (pred_dir / "test_timing.json").write_text(json.dumps(timing, indent=2), encoding="utf-8")
    print(f"Best params ({metric}={best['score']:.4f}): {best['params']}")
    print(f"Saved predictions to {pred_dir / 'test.jsonl'}")


if __name__ == "__main__":
    main()

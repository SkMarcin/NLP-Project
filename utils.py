import argparse
import json
from pathlib import Path

import pandas as pd
import yaml


def load_config(path, overrides=None):
    with open(path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    for item in overrides or []:
        key_path, raw_val = item.split("=", 1)
        keys = key_path.split(".")
        cur = cfg
        for k in keys[:-1]:
            cur = cur.setdefault(k, {})
        cur[keys[-1]] = yaml.safe_load(raw_val)

    return cfg


def parse_args(description):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--config", required=True, help="Path to YAML config file.")
    parser.add_argument("--set", dest="overrides", action="append", default=[], help="Override key.subkey=value.")
    return parser


def load_polemo(data_cfg):
    raw_dir = Path(data_cfg["raw_dir"])
    label_map = data_cfg["label_mapping"]
    splits = {}

    for split_name, filename in data_cfg["splits"].items():
        path = raw_dir / filename
        rows = []
        with open(path, "r", encoding="utf-8") as f:
            for i, line in enumerate(f):
                line = line.strip()
                if not line:
                    continue
                if i == 0 and line == "version https://git-lfs.github.com/spec/v1":
                    raise ValueError(f"{path} is a Git LFS pointer. Download the actual dataset file first.")

                tokens = line.split()
                if tokens[0] in label_map:
                    label = label_map[tokens[0]]
                    text = line[len(tokens[0]):].strip()
                elif tokens[-1] in label_map:
                    label = label_map[tokens[-1]]
                    text = line[:-len(tokens[-1])].strip()
                else:
                    raise ValueError(f"Unknown label in {path} line {i + 1}: {line[:80]!r}")

                rows.append({"id": f"{split_name}_{len(rows)}", "text": text, "label": label})
        splits[split_name] = pd.DataFrame(rows)

    return splits


def save_predictions(df, probs, model_classes, class_names, output_path):
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    col_idx = [list(model_classes).index(c) for c in class_names]
    probs = probs[:, col_idx]
    preds = probs.argmax(axis=1)

    with open(output_path, "w", encoding="utf-8") as f:
        for i, row in enumerate(df.itertuples(index=False)):
            record = {
                "id": str(row.id),
                "y_true": str(row.label),
                "y_pred": class_names[int(preds[i])],
                "probs": {c: float(probs[i, j]) for j, c in enumerate(class_names)},
            }
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

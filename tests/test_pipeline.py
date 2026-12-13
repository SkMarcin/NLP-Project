import numpy as np
import pytest

from evaluate import compute_ece, evaluate_predictions
from utils import load_config, load_polemo


def test_load_config_overrides(tmp_path):
    cfg_file = tmp_path / "cfg.yaml"
    cfg_file.write_text("seed: 1\nlogreg:\n  C: 1.0\n", encoding="utf-8")
    cfg = load_config(cfg_file, ["seed=7", "logreg.C=2.5"])
    assert cfg["seed"] == 7
    assert cfg["logreg"]["C"] == 2.5


def test_load_polemo_prefix_and_suffix(tmp_path):
    (tmp_path / "train.txt").write_text("__label__meta_plus_m Super hotel\nSłabo __label__meta_minus_m\n", encoding="utf-8")
    data_cfg = {
        "raw_dir": str(tmp_path),
        "splits": {"train": "train.txt"},
        "label_mapping": {"__label__meta_plus_m": "plus", "__label__meta_minus_m": "minus"},
    }
    df = load_polemo(data_cfg)["train"]
    assert df["label"].tolist() == ["plus", "minus"]
    assert df["text"].tolist() == ["Super hotel", "Słabo"]


def test_compute_ece():
    y_true = np.array([0, 1])
    probs = np.array([[0.9, 0.1], [0.9, 0.1]])
    ece, _ = compute_ece(y_true, probs, n_bins=10)
    assert ece == pytest.approx(0.4, abs=1e-6)


def test_evaluate_predictions(tmp_path):
    preds = tmp_path / "preds.jsonl"
    preds.write_text(
        '{"id":"1","y_true":"plus","y_pred":"plus","probs":{"minus":0.1,"plus":0.8,"amb":0.05,"zero":0.05}}\n',
        encoding="utf-8",
    )
    eval_cfg = {
        "class_names": ["minus", "plus", "amb", "zero"],
        "ece_bins": 5,
        "cost": {"currency": "PLN", "cpu_hourly_rate": 0.2, "gpu_hourly_rate": 1.2},
    }
    metrics = evaluate_predictions(preds, eval_cfg, "test_model")
    assert metrics["accuracy"] == 1.0
    assert metrics["ece"] == pytest.approx(0.2, abs=1e-6)

# Porównanie metod klasyfikacji tekstu (PolEmo 2.0)

Projekt z przedmiotu *Wprowadzenie do przetwarzania języka naturalnego* porównujący cztery podejścia do analizy sentymentu opinii konsumenckich na zbiorze **PolEmo 2.0 (`all-text`)**:
1. `TF-IDF + regresja logistyczna` (`train_tfidf.py`)
2. `HerBERT` (`allegro/herbert-base-cased`)
3. `Basal-2.0-mini` (`choice`, `tak/nie`, `score`)
4. `Bielik v3 4.5B` (`zero-shot`, `few-shot`)

Wszystkie parametry są trzymane w `configs/*.yaml` (z możliwością nadpisania przez `--set`).

## 1. Środowisko i dane

```bash
source .venv/bin/activate
```

Pliki `all.text.train.txt`, `all.text.dev.txt`, `all.text.test.txt` z `clarin-pl/polemo2-official` umieść w katalogu `data/` (lub ustaw własną ścieżkę w `configs/data.yaml`).

## 2. Model bazowy: TF-IDF + regresja logistyczna

```bash
python train_tfidf.py --config configs/tfidf_logreg.yaml
```

Opcjonalne nadpisanie parametrów z linii poleceń:
```bash
python train_tfidf.py --config configs/tfidf_logreg.yaml --set tuning.selection_metric=macro_f1
```

## 3. Ewaluacja, kalibracja (ECE) i wykresy

```bash
python evaluate.py \
  --config configs/eval.yaml \
  --predictions results/predictions/tfidf_logreg/test.jsonl \
  --timing results/predictions/tfidf_logreg/test_timing.json \
  --name tfidf_logreg
```

## 4. Testy

```bash
pytest
```

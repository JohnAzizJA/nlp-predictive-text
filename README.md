# Predictive Text — Sentence Autocomplete with LSTM / GRU

NLP course project #9. Given what a user has typed so far, the system **suggests the next word**,
**completes the word being typed**, and **completes the whole sentence**. A general language model
is first trained on general English, then **fine-tuned on a specific user's writing** so the
suggestions follow that user's style.

| | |
|---|---|
| **Techniques** | LSTM and GRU recurrent neural networks (Keras) |
| **General dataset** | Brown corpus (NLTK) — ~57k sentences, 1.16M words, 15 genres |
| **User-style datasets** | Project Gutenberg (NLTK): Jane Austen, G. K. Chesterton, William Shakespeare — 3 books each; every author plays the role of one "user" |
| **Split** | 80 % train / 20 % test by sentence; 10 % of train used for validation (early stopping) |
| **Metrics** | Top-1 accuracy, Top-3 accuracy, confusion matrix, precision / recall / F1, perplexity |

## Pipeline

```
raw text ─► cleaning (lowercase, regex) ─► sentence + word tokenization ─► vocabulary (10k, <unk>)
        ─► sliding window: 5 previous words → next word ─► Embedding(100) → LSTM|GRU(128) → Dropout → Dense softmax
        ─► train on Brown (general model) ─► fine-tune per author (personalised models)
        ─► evaluate on held-out test sentences ─► Streamlit demo
```

## Setup

```bash
pip install -r requirements.txt
```

The NLTK corpora (`brown`, `gutenberg`, `punkt_tab`) download automatically on first run.
Keras uses the **PyTorch** backend by default (set in `src/config.py`); set `KERAS_BACKEND=tensorflow` to use TensorFlow instead.

## Usage

```bash
python -m src.train            # train general + personalised LSTM and GRU models (~2 h on CPU)
python -m src.train --quick    # 1-minute smoke test of the whole pipeline
python -m src.evaluate         # metrics, confusion matrices and charts → results/
streamlit run app.py           # interactive demo
python -m pytest               # unit tests
```

## Project structure

```
src/
  config.py       paths, dataset choice, hyper-parameters
  preprocess.py   cleaning, tokenization, Vocabulary, sliding-window samples
  data.py         corpus loading and train/val/test split
  model.py        LSTM / GRU model definition
  train.py        general training + per-author fine-tuning
  evaluate.py     test-set metrics, confusion matrices, charts, example completions
  predict.py      Predictor: suggest() and complete()
app.py            Streamlit demo
tests/            pytest unit tests
results/          metrics, figures (generated)
models/           trained models + vocab.json (generated, not in git)
report/           project report and presentation
```

## Results

See [`results/metrics.md`](results/metrics.md) and the figures in `results/`, and the full discussion in
[`report/report.md`](report/report.md).

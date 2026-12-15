# Predictive Text: Sentence Autocomplete with HMM, RNN, LSTM, GRU and Transformer

NLP course project #9. Given what a user has typed so far, the system **suggests the next word**,
**completes the word being typed**, and **completes the whole sentence**. Five language-model
families are built and compared on exactly the same task. Each is first trained on general English
and then **personalised to one user's writing style**.

| | |
|---|---|
| **Models** | Hidden Markov Model · simple RNN · LSTM · GRU · Transformer |
| **General dataset** | Brown corpus (NLTK): ~56k sentences, 15 genres, POS-tagged |
| **User-style datasets** | Project Gutenberg (NLTK): Jane Austen, G. K. Chesterton, William Shakespeare, 3 books each. Each author plays one "user" |
| **Task** | previous 20 words → next word (10k-word vocabulary) |
| **Split** | 80 % train / 20 % test by sentence; 10 % of train held out for validation (early stopping) |
| **Metrics** | Top-1 and Top-3 accuracy, perplexity, confusion matrix, macro precision / recall / F1 |

## The five models

| Model | How it predicts the next word | How it is personalised |
|---|---|---|
| **HMM** | Hidden states are 84 Brown POS tags and observations are words. The forward algorithm gives the tag belief after the context, then `P(w) = Σ P(w \| tag') P(tag' \| tag) α(tag)` | MAP **Baum-Welch** (EM) on the author's untagged text, with the general HMM as prior |
| **RNN** | Embedding(100) → SimpleRNN(128) → softmax | fine-tuning at a lower learning rate |
| **LSTM** | Embedding(100) → LSTM(128) → softmax | fine-tuning |
| **GRU** | Embedding(100) → GRU(128) → softmax | fine-tuning |
| **Transformer** | token + position embedding(128) → 2 causal self-attention blocks (4 heads) → last position → softmax | fine-tuning |

## Pipeline

```
raw text ─► cleaning (lowercase, regex) ─► sentence + word tokenization ─► vocabulary (10k, <unk>, <eos>)
        ─► sliding window: 20 previous words → next word
        ─► train on Brown (general models)  ─► adapt per author (personalised models)
        ─► evaluate on held-out test sentences ─► figures + report ─► Streamlit demo
```

## Setup

The project is managed with [uv](https://docs.astral.sh/uv/). Python version, dependencies and the
lockfile (`uv.lock`) are all in the repo:

```bash
uv sync                                # creates .venv with the exact locked versions
```

On Windows and Linux, uv installs the **CUDA 12.8 build of PyTorch**, so training runs on an NVIDIA
GPU when one is present and falls back to CPU otherwise. Without uv, `pip install -e .` installs the
same dependencies from `pyproject.toml` (CPU build of PyTorch).

The NLTK data (`brown`, `gutenberg`, `punkt`, `punkt_tab`) downloads automatically on first run.
Keras uses the **PyTorch** backend by default (set in `predictive_text/config.py`). Set
`KERAS_BACKEND=tensorflow` to use TensorFlow instead.

## Usage

```bash
uv run python -m predictive_text.train                  # train all 5 families, general + 3 personalised each
uv run python -m predictive_text.train --models hmm gru # only some families
uv run python -m predictive_text.train --resume         # continue an interrupted run
uv run python -m predictive_text.train --quick          # 2-minute smoke test of the whole pipeline
uv run python -m predictive_text.evaluate               # metrics, confusion matrices, figures → results/
uv run python -m predictive_text.experiments            # context 5 vs 20 x 3 seeds → results/experiments/
uv run streamlit run app.py                             # interactive demo
uv run pytest                                           # unit tests
uvx ruff check .                                        # lint (config in pyproject.toml)
```

## Project structure

```
predictive_text/                 the Python package
├── config.py                    paths, datasets, hyper-parameters of every model
├── data/
│   ├── corpora.py               Brown (with POS tags) + Gutenberg loading, train/val/test split
│   └── preprocessing.py         cleaning, tokenization, Vocabulary, sliding-window samples
├── models/
│   ├── __init__.py              registry: model_path / load_model / save_model
│   ├── hmm.py                   HMM: supervised MLE, Baum-Welch adaptation, forward, Viterbi
│   ├── neural.py                RNN / LSTM / GRU / Transformer builders
│   └── layers.py                Transformer layers (position embedding, attention block)
├── inference/predictor.py       Predictor: suggest() and complete(), works with every family
├── evaluation/
│   ├── metrics.py               accuracy, top-k, perplexity, baseline, macro P/R/F1
│   └── plots.py                 all report figures
├── train.py                     CLI: training
├── evaluate.py                  CLI: evaluation
└── experiments.py               CLI: context-length x seed robustness experiments
app.py                           Streamlit demo
tests/                           pytest unit tests (preprocessing, HMM, neural models, predictor)
results/
├── metrics/                     metrics.csv / .md, examples.md, training histories and logs
├── figures/                     model comparison, personalisation gain, training curves, HMM transitions
├── confusion/                   confusion matrices + per-word classification reports
└── experiments/                 context x seed runs (runs.csv) and mean ± std summary
report/report.md                 project report
models/                          trained weights + vocab.json (generated, not in git)
```

## Results

See [`report/report.md`](report/report.md) for the full discussion,
[`results/metrics/metrics.md`](results/metrics/metrics.md) for every number, and the figures in
[`results/figures/`](results/figures/).

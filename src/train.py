"""Train the general LSTM/GRU models on Brown, then fine-tune one copy per author.

Usage:
    python -m src.train                 # full training (all model types)
    python -m src.train --models lstm   # only the LSTM
    python -m src.train --quick         # tiny run to check the pipeline end-to-end
"""
import argparse
import json
import time

from src import config

import keras
import numpy as np

from src.data import load_all_splits
from src.model import build_model, compile_model, model_path
from src.preprocess import Vocabulary, make_sequences


def build_vocab(datasets) -> Vocabulary:
    """Vocabulary from TRAIN splits only (general + all authors) so personal words are covered."""
    train_sents = [s for ds in datasets.values() for s in ds["train"]]
    return Vocabulary.build(train_sents, max_size=config.VOCAB_SIZE, min_freq=config.MIN_FREQ)


def to_arrays(datasets, vocab):
    """Turn every split of every corpus into (X, y) arrays."""
    return {
        name: {split: make_sequences(sents, vocab, config.SEQ_LEN) for split, sents in ds.items()}
        for name, ds in datasets.items()
    }


def _fit(model, data, epochs, tag):
    (X_tr, y_tr), (X_val, y_val) = data["train"], data["val"]
    print(f"\n=== {tag}: {len(X_tr):,} train / {len(X_val):,} val samples ===")
    start = time.time()
    history = model.fit(
        X_tr, y_tr,
        validation_data=(X_val, y_val),
        epochs=epochs,
        batch_size=config.BATCH_SIZE,
        callbacks=[keras.callbacks.EarlyStopping(monitor="val_loss", patience=config.PATIENCE, restore_best_weights=True)],
        verbose=2,
    )
    print(f"{tag} done in {time.time() - start:.0f}s")
    return {k: [float(v) for v in vals] for k, vals in history.history.items()}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+", default=config.MODEL_TYPES, choices=config.MODEL_TYPES)
    parser.add_argument("--quick", action="store_true", help="tiny subset, 1 epoch: smoke test only")
    args = parser.parse_args()

    keras.utils.set_random_seed(config.SEED)
    config.MODELS_DIR.mkdir(exist_ok=True)
    config.RESULTS_DIR.mkdir(exist_ok=True)

    print("Loading and pre-processing corpora ...")
    datasets = load_all_splits()
    if args.quick:
        datasets = {n: {s: v[:300] for s, v in ds.items()} for n, ds in datasets.items()}
    for name, ds in datasets.items():
        print(f"  {name:12s} " + "  ".join(f"{s}={len(v):,} sents" for s, v in ds.items()))

    vocab = build_vocab(datasets)
    vocab.save(config.MODELS_DIR / "vocab.json")
    print(f"Vocabulary size: {len(vocab):,}")

    arrays = to_arrays(datasets, vocab)
    general_epochs = 1 if args.quick else config.GENERAL_EPOCHS
    finetune_epochs = 1 if args.quick else config.FINETUNE_EPOCHS

    histories_file = config.RESULTS_DIR / "histories.json"
    histories = json.loads(histories_file.read_text()) if histories_file.exists() else {}

    for kind in args.models:
        # 1) General model on Brown
        model = build_model(kind, len(vocab))
        if kind == args.models[0]:
            model.summary()
        histories[f"{kind}_general"] = _fit(model, arrays["general"], general_epochs, f"{kind.upper()} general")
        model.save(model_path(kind, "general"))

        # 2) Personalised copies: fine-tune the general weights on each author's train split
        for author in config.AUTHORS:
            personal = keras.models.load_model(model_path(kind, "general"))
            compile_model(personal, config.FINETUNE_LR)
            histories[f"{kind}_{author}"] = _fit(personal, arrays[author], finetune_epochs, f"{kind.upper()} -> {author}")
            personal.save(model_path(kind, author))

        histories_file.write_text(json.dumps(histories, indent=1))

    print("\nAll models saved to", config.MODELS_DIR)


if __name__ == "__main__":
    np.set_printoptions(precision=3)
    main()

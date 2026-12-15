"""Train every model family on Brown, then personalise one copy per author.

    HMM                        supervised MLE on Brown POS tags -> MAP Baum-Welch per author
    RNN / LSTM / GRU / Transf. trained on Brown -> fine-tuned per author (lower learning rate)

Usage:
    python -m predictive_text.train                       # everything (hmm rnn lstm gru transformer)
    python -m predictive_text.train --models hmm gru      # a subset
    python -m predictive_text.train --resume              # skip models that are already saved
    python -m predictive_text.train --quick               # tiny run to check the pipeline end-to-end
"""
import argparse
import json
import time

import keras
import numpy as np

from predictive_text import config
from predictive_text.data.corpora import load_all_splits, load_general_splits
from predictive_text.data.preprocessing import Vocabulary, make_sequences
from predictive_text.models import HMMLanguageModel, is_trained, load_model, save_model
from predictive_text.models.neural import build_neural_model, compile_model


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


def _fit(model, data, epochs, tag) -> dict:
    (X_tr, y_tr), (X_val, y_val) = data["train"], data["val"]
    print(f"\n=== {tag}: {len(X_tr):,} train / {len(X_val):,} val samples ===", flush=True)
    start = time.time()
    history = model.fit(
        X_tr, y_tr,
        validation_data=(X_val, y_val),
        epochs=epochs,
        batch_size=config.BATCH_SIZE,
        callbacks=[keras.callbacks.EarlyStopping(monitor="val_loss", patience=config.PATIENCE, restore_best_weights=True)],
        verbose=2,
    )
    seconds = time.time() - start
    print(f"{tag} done in {seconds:.0f}s", flush=True)
    return {**{k: [float(v) for v in vals] for k, vals in history.history.items()}, "seconds": seconds}


def train_hmm(datasets, vocab, quick: bool, resume: bool, histories: dict) -> None:
    if not (resume and is_trained("hmm", "general")):
        print("\n=== HMM general: supervised MLE on Brown POS tags ===", flush=True)
        start = time.time()
        tagged = load_general_splits(with_tags=True)["train"]
        if quick:
            tagged = tagged[:300]
        hmm = HMMLanguageModel.fit_supervised(tagged, vocab)
        save_model(hmm, "hmm", "general")
        histories["hmm_general"] = {"seconds": time.time() - start}
        print(hmm.summary(), flush=True)
    general = load_model("hmm", "general")

    for author in config.AUTHORS:
        if resume and is_trained("hmm", author):
            continue
        print(f"\n=== HMM -> {author}: MAP Baum-Welch on {len(datasets[author]['train']):,} sentences ===", flush=True)
        start = time.time()
        personal = general.adapt(datasets[author]["train"], vocab, iterations=1 if quick else config.HMM_EM_ITERATIONS)
        save_model(personal, "hmm", author)
        histories[f"hmm_{author}"] = {"seconds": time.time() - start}


def train_neural(kind, arrays, vocab, quick: bool, resume: bool, histories: dict) -> None:
    general_epochs = 1 if quick else config.GENERAL_EPOCHS
    finetune_epochs = 1 if quick else config.FINETUNE_EPOCHS

    # 1) General model on Brown
    if not (resume and is_trained(kind, "general")):
        model = build_neural_model(kind, len(vocab))
        model.summary()
        histories[f"{kind}_general"] = _fit(model, arrays["general"], general_epochs, f"{kind.upper()} general")
        save_model(model, kind, "general")

    # 2) Personalised copies: fine-tune the general weights on each author's train split
    for author in config.AUTHORS:
        if resume and is_trained(kind, author):
            continue
        personal = load_model(kind, "general")
        compile_model(personal, config.FINETUNE_LR)
        histories[f"{kind}_{author}"] = _fit(personal, arrays[author], finetune_epochs, f"{kind.upper()} -> {author}")
        save_model(personal, kind, author)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--models", nargs="+", default=config.MODEL_TYPES, choices=config.MODEL_TYPES)
    parser.add_argument("--quick", action="store_true", help="tiny subset, 1 epoch: smoke test only")
    parser.add_argument("--resume", action="store_true", help="skip models that already exist in models/")
    args = parser.parse_args()

    np.set_printoptions(precision=3)
    for d in (config.MODELS_DIR, config.METRICS_DIR):
        d.mkdir(parents=True, exist_ok=True)

    print("Loading and pre-processing corpora ...", flush=True)
    datasets = load_all_splits()
    if args.quick:
        datasets = {n: {s: v[:300] for s, v in ds.items()} for n, ds in datasets.items()}
    for name, ds in datasets.items():
        print(f"  {name:12s} " + "  ".join(f"{s}={len(v):,} sents" for s, v in ds.items()))

    vocab_file = config.MODELS_DIR / "vocab.json"
    if args.resume and vocab_file.exists():
        vocab = Vocabulary.load(vocab_file)
    else:
        vocab = build_vocab(datasets)
        vocab.save(vocab_file)
    print(f"Vocabulary size: {len(vocab):,}")

    histories_file = config.METRICS_DIR / "histories.json"
    histories = json.loads(histories_file.read_text()) if histories_file.exists() else {}

    arrays = None
    for kind in args.models:
        keras.utils.set_random_seed(config.SEED)  # per family: --resume gives the same result as a full run
        if kind == "hmm":
            train_hmm(datasets, vocab, args.quick, args.resume, histories)
        else:
            arrays = arrays or to_arrays(datasets, vocab)
            train_neural(kind, arrays, vocab, args.quick, args.resume, histories)
        histories_file.write_text(json.dumps(histories, indent=1))

    print("\nAll models saved to", config.MODELS_DIR.name + "/")


if __name__ == "__main__":
    main()

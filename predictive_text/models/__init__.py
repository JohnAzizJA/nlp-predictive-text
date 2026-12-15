"""Model registry: one place to build, locate, save and load every model family.

    hmm          Hidden Markov Model (POS-tag states)          models/hmm_<style>.npz
    rnn          simple (Elman) recurrent network              models/rnn_<style>.keras
    lstm         Long Short-Term Memory                        models/lstm_<style>.keras
    gru          Gated Recurrent Unit                          models/gru_<style>.keras
    transformer  causal self-attention (2 blocks, 4 heads)     models/transformer_<style>.keras

Every loaded model answers `predict_on_batch(X) -> (n, vocab)` next-word probabilities.
"""
from pathlib import Path

from predictive_text import config
from predictive_text.models.hmm import HMMLanguageModel

MODEL_LABELS = {"hmm": "HMM", "rnn": "RNN", "lstm": "LSTM", "gru": "GRU", "transformer": "Transformer"}


def model_path(kind: str, style: str) -> Path:
    """models/lstm_general.keras, models/hmm_austen.npz, ..."""
    suffix = ".npz" if kind == "hmm" else ".keras"
    return config.MODELS_DIR / f"{kind}_{style}{suffix}"


def is_trained(kind: str, style: str) -> bool:
    return model_path(kind, style).exists()


def load_model(kind: str, style: str):
    path = model_path(kind, style)
    if kind == "hmm":
        return HMMLanguageModel.load(path)
    import keras

    import predictive_text.models.layers  # noqa: F401  (registers the Transformer layers)

    return keras.models.load_model(path)


def save_model(model, kind: str, style: str) -> Path:
    path = model_path(kind, style)
    path.parent.mkdir(parents=True, exist_ok=True)
    model.save(path)
    return path


__all__ = ["MODEL_LABELS", "HMMLanguageModel", "is_trained", "load_model", "model_path", "save_model"]

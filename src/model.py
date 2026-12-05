"""Recurrent language models (LSTM / GRU) for next-word prediction."""
from src import config  # noqa: F401  (sets KERAS_BACKEND before keras is imported)

import keras
from keras import layers


def build_model(
    kind: str,
    vocab_size: int,
    seq_len: int = config.SEQ_LEN,
    embed_dim: int = config.EMBED_DIM,
    units: int = config.HIDDEN_UNITS,
    dropout: float = config.DROPOUT,
    learning_rate: float = config.GENERAL_LR,
) -> keras.Model:
    """Embedding -> LSTM|GRU -> Dropout -> Dense(softmax over the vocabulary)."""
    recurrent = {"lstm": layers.LSTM, "gru": layers.GRU}
    if kind not in recurrent:
        raise ValueError(f"kind must be one of {list(recurrent)}, got {kind!r}")

    model = keras.Sequential(
        [
            keras.Input(shape=(seq_len,), dtype="int32"),
            layers.Embedding(vocab_size, embed_dim, name="embedding"),
            recurrent[kind](units, name=kind),
            layers.Dropout(dropout),
            layers.Dense(vocab_size, activation="softmax", name="output"),
        ],
        name=f"{kind}_lm",
    )
    compile_model(model, learning_rate)
    return model


def compile_model(model: keras.Model, learning_rate: float) -> None:
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=learning_rate, clipnorm=1.0),  # clipping vs exploding gradients
        loss="sparse_categorical_crossentropy",
        metrics=[
            keras.metrics.SparseCategoricalAccuracy(name="acc"),
            keras.metrics.SparseTopKCategoricalAccuracy(k=config.TOP_K, name=f"top{config.TOP_K}"),
        ],
    )


def model_path(kind: str, style: str):
    """models/lstm_general.keras, models/gru_austen.keras, ..."""
    return config.MODELS_DIR / f"{kind}_{style}.keras"

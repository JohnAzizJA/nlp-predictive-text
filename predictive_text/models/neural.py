"""Neural language models for next-word prediction: simple RNN, LSTM, GRU and Transformer.

All four share the same interface: input = the previous `seq_len` word ids (left-padded),
output = a softmax distribution over the vocabulary for the next word.
"""
from predictive_text import config  # noqa: F401  (sets KERAS_BACKEND before keras is imported)

import keras
from keras import layers

from predictive_text.models.layers import LastToken, TokenAndPositionEmbedding, TransformerBlock

_RECURRENT = {"rnn": layers.SimpleRNN, "lstm": layers.LSTM, "gru": layers.GRU}


def build_recurrent(
    kind: str,
    vocab_size: int,
    seq_len: int = config.SEQ_LEN,
    embed_dim: int = config.EMBED_DIM,
    units: int = config.HIDDEN_UNITS,
    dropout: float = config.DROPOUT,
) -> keras.Model:
    """Embedding -> SimpleRNN | LSTM | GRU -> Dropout -> Dense(softmax over the vocabulary)."""
    return keras.Sequential(
        [
            keras.Input(shape=(seq_len,), dtype="int32"),
            layers.Embedding(vocab_size, embed_dim, name="embedding"),
            _RECURRENT[kind](units, name=kind),
            layers.Dropout(dropout),
            layers.Dense(vocab_size, activation="softmax", name="output"),
        ],
        name=f"{kind}_lm",
    )


def build_transformer(
    vocab_size: int,
    seq_len: int = config.SEQ_LEN,
    dim: int = config.TF_DIM,
    heads: int = config.TF_HEADS,
    ff_dim: int = config.TF_FF_DIM,
    num_layers: int = config.TF_LAYERS,
    dropout: float = config.TF_DROPOUT,
) -> keras.Model:
    """Token + position embedding -> N causal Transformer blocks -> last position -> Dense(softmax)."""
    inputs = keras.Input(shape=(seq_len,), dtype="int32")
    x = TokenAndPositionEmbedding(vocab_size, seq_len, dim, name="embedding")(inputs)
    for i in range(num_layers):
        x = TransformerBlock(dim, heads, ff_dim, dropout, name=f"block_{i}")(x)
    x = layers.LayerNormalization(epsilon=1e-6, name="final_norm")(x)
    x = LastToken(name="last_token")(x)
    x = layers.Dropout(dropout)(x)
    outputs = layers.Dense(vocab_size, activation="softmax", name="output")(x)
    return keras.Model(inputs, outputs, name="transformer_lm")


def build_neural_model(kind: str, vocab_size: int, learning_rate: float = config.GENERAL_LR, **kwargs) -> keras.Model:
    """Build and compile one of: rnn, lstm, gru, transformer."""
    if kind in _RECURRENT:
        model = build_recurrent(kind, vocab_size, **kwargs)
    elif kind == "transformer":
        model = build_transformer(vocab_size, **kwargs)
    else:
        raise ValueError(f"kind must be one of {config.NEURAL_TYPES}, got {kind!r}")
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

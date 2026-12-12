"""Custom Keras layers for the Transformer language model.

All layers are registered as serializable so `.keras` files reload without extra arguments.
"""
from predictive_text import config  # noqa: F401  (sets KERAS_BACKEND before keras is imported)

import keras
from keras import layers, ops

_PACKAGE = "predictive_text"


@keras.saving.register_keras_serializable(package=_PACKAGE)
class TokenAndPositionEmbedding(layers.Layer):
    """Word embedding + learned absolute position embedding (order information for attention)."""

    def __init__(self, vocab_size: int, seq_len: int, dim: int, **kwargs):
        super().__init__(**kwargs)
        self.vocab_size, self.seq_len, self.dim = vocab_size, seq_len, dim
        self.token_emb = layers.Embedding(vocab_size, dim, name="token_embedding")
        self.pos_emb = layers.Embedding(seq_len, dim, name="position_embedding")

    def build(self, input_shape):
        self.token_emb.build(input_shape)
        self.pos_emb.build((self.seq_len,))
        super().build(input_shape)

    def call(self, x):
        positions = ops.arange(0, ops.shape(x)[-1], dtype="int32")
        return self.token_emb(x) + self.pos_emb(positions)

    def get_config(self):
        return {**super().get_config(), "vocab_size": self.vocab_size, "seq_len": self.seq_len, "dim": self.dim}


@keras.saving.register_keras_serializable(package=_PACKAGE)
class TransformerBlock(layers.Layer):
    """Pre-norm Transformer block: multi-head self-attention + position-wise feed-forward, with residuals."""

    def __init__(self, dim: int, heads: int, ff_dim: int, dropout: float = 0.1, **kwargs):
        super().__init__(**kwargs)
        self.dim, self.heads, self.ff_dim, self.dropout_rate = dim, heads, ff_dim, dropout
        self.norm1 = layers.LayerNormalization(epsilon=1e-6)
        self.attn = layers.MultiHeadAttention(num_heads=heads, key_dim=dim // heads, dropout=dropout)
        self.norm2 = layers.LayerNormalization(epsilon=1e-6)
        self.ff1 = layers.Dense(ff_dim, activation="gelu")
        self.ff2 = layers.Dense(dim)
        self.drop = layers.Dropout(dropout)

    def build(self, input_shape):
        self.norm1.build(input_shape)
        self.attn.build(input_shape, input_shape)
        self.norm2.build(input_shape)
        self.ff1.build(input_shape)
        self.ff2.build((*input_shape[:-1], self.ff_dim))
        super().build(input_shape)

    def call(self, x, training=None):
        h = self.norm1(x)
        # Causal mask: position t only attends to positions <= t, as in a GPT-style decoder.
        x = x + self.drop(self.attn(h, h, use_causal_mask=True, training=training), training=training)
        h = self.norm2(x)
        return x + self.drop(self.ff2(self.ff1(h)), training=training)

    def get_config(self):
        return {**super().get_config(), "dim": self.dim, "heads": self.heads, "ff_dim": self.ff_dim,
                "dropout": self.dropout_rate}


@keras.saving.register_keras_serializable(package=_PACKAGE)
class LastToken(layers.Layer):
    """Keep the representation of the last position: it has attended to the whole context."""

    def call(self, x):
        return x[:, -1, :]

    def compute_output_shape(self, input_shape):
        return (input_shape[0], input_shape[-1])

"""Predictive text: next-word suggestion and sentence completion.

Five language-model families are compared on the same task (previous 5 words -> next word):
HMM, simple RNN, LSTM, GRU and Transformer. Each is trained on general English (Brown)
and then personalised to one "user" (a Gutenberg author).
"""
from predictive_text import config  # noqa: F401  (sets KERAS_BACKEND before keras is imported)

__version__ = "2.0.0"

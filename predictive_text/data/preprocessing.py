"""Text pre-processing: cleaning, tokenization, vocabulary and training samples.

Design note: stop-word removal, stemming and lemmatization are deliberately NOT
applied. An autocomplete model must predict the real next word ("the", "running",
...), so those steps would destroy exactly what we want to learn.
"""
import json
import re
from collections import Counter

import numpy as np

PAD, UNK, EOS = "<pad>", "<unk>", "<eos>"
SPECIAL_TOKENS = [PAD, UNK, EOS]

_WORD_RE = re.compile(r"[a-z]+(?:'[a-z]+)?")
_BRACKET_RE = re.compile(r"\[[^\]]*\]")   # e.g. "[Emma by Jane Austen 1816]"
_SPACE_RE = re.compile(r"\s+")


def clean_text(text: str) -> str:
    """Lower-case, drop bracketed editorial notes, normalise quotes and spaces."""
    text = text.lower()
    text = _BRACKET_RE.sub(" ", text)
    text = text.replace("’", "'").replace("`", "'")
    text = text.replace("_", " ")
    return _SPACE_RE.sub(" ", text).strip()


def tokenize(text: str) -> list[str]:
    """Regex word tokenizer. Keeps inner apostrophes (don't, o'er); drops punctuation and digits."""
    return _WORD_RE.findall(clean_text(text))


def split_sentences(text: str) -> list[str]:
    """Sentence tokenization with NLTK's Punkt model."""
    import nltk

    return nltk.sent_tokenize(text)


class Vocabulary:
    """Maps words <-> integer ids. Index 0 = <pad>, 1 = <unk>, 2 = <eos>."""

    def __init__(self, words: list[str]):
        self.itos = list(SPECIAL_TOKENS) + [w for w in words if w not in SPECIAL_TOKENS]
        self.stoi = {w: i for i, w in enumerate(self.itos)}

    @classmethod
    def build(cls, tokenized_sentences, max_size: int, min_freq: int = 1) -> "Vocabulary":
        counts = Counter(tok for sent in tokenized_sentences for tok in sent)
        words = [w for w, c in counts.most_common() if c >= min_freq]
        return cls(words[: max_size - len(SPECIAL_TOKENS)])

    def __len__(self) -> int:
        return len(self.itos)

    def __contains__(self, word: str) -> bool:
        return word in self.stoi

    @property
    def pad_id(self) -> int:
        return self.stoi[PAD]

    @property
    def unk_id(self) -> int:
        return self.stoi[UNK]

    @property
    def eos_id(self) -> int:
        return self.stoi[EOS]

    def encode(self, tokens: list[str]) -> list[int]:
        return [self.stoi.get(t, self.unk_id) for t in tokens]

    def decode(self, ids) -> list[str]:
        return [self.itos[int(i)] for i in ids]

    def save(self, path) -> None:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.itos, f)

    @classmethod
    def load(cls, path) -> "Vocabulary":
        with open(path, encoding="utf-8") as f:
            itos = json.load(f)
        return cls(itos[len(SPECIAL_TOKENS):])


def make_sequences(tokenized_sentences, vocab: Vocabulary, seq_len: int):
    """Sliding window: previous `seq_len` words (left-padded) -> next word.

    Every sentence ends with <eos> so the model learns where sentences stop.
    Samples whose target is <unk> are skipped: the system can never usefully
    suggest an unknown word.
    Returns X of shape (n, seq_len) and y of shape (n,), both int32.
    """
    X, y = [], []
    for sent in tokenized_sentences:
        ids = vocab.encode(sent) + [vocab.eos_id]
        padded = [vocab.pad_id] * seq_len + ids
        for i, target in enumerate(ids):
            if target == vocab.unk_id:
                continue
            X.append(padded[i : i + seq_len])
            y.append(target)
    if not X:
        return np.zeros((0, seq_len), dtype=np.int32), np.zeros((0,), dtype=np.int32)
    return np.asarray(X, dtype=np.int32), np.asarray(y, dtype=np.int32)


def encode_context(tokens: list[str], vocab: Vocabulary, seq_len: int) -> np.ndarray:
    """Encode the last `seq_len` words of a prompt as one model input row."""
    ids = vocab.encode(tokens)[-seq_len:]
    ids = [vocab.pad_id] * (seq_len - len(ids)) + ids
    return np.asarray([ids], dtype=np.int32)

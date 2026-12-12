"""Corpus loading and train / validation / test splitting.

* General English: the Brown corpus. It is POS-tagged, so every token keeps its
  tag; the tags are the hidden states of the HMM (neural models ignore them).
* User styles: three Project Gutenberg authors, three books each.
"""
from functools import lru_cache

import nltk
from sklearn.model_selection import train_test_split

from predictive_text import config
from predictive_text.data.preprocessing import split_sentences, tokenize

_NLTK_PACKAGES = {
    "brown": "corpora/brown",
    "gutenberg": "corpora/gutenberg",
    "punkt": "tokenizers/punkt",
    "punkt_tab": "tokenizers/punkt_tab",
}

Sentence = list[str]


def ensure_nltk_data() -> None:
    for pkg, path in _NLTK_PACKAGES.items():
        try:
            nltk.data.find(path)
        except LookupError:
            nltk.download(pkg, quiet=True)


def simplify_brown_tag(tag: str) -> str:
    """'NN-TL' -> 'NN', 'FW-NN' -> 'FW' (drop title / headline / foreign suffixes)."""
    return tag if tag.startswith("-") else tag.split("-")[0]


def tokenize_tagged(tagged_sentence) -> tuple[Sentence, list[str]]:
    """Tokenize each (word, tag) pair with the project tokenizer, keeping the tag aligned.

    Punctuation and numbers tokenize to nothing and disappear; a hyphenated word such as
    'well-known' becomes two tokens that share the tag.
    """
    tokens, tags = [], []
    for word, tag in tagged_sentence:
        for tok in tokenize(word):
            tokens.append(tok)
            tags.append(simplify_brown_tag(tag))
    return tokens, tags


@lru_cache(maxsize=1)
def load_general_tagged() -> tuple[tuple[Sentence, list[str]], ...]:
    """Brown corpus (~57k sentences, 15 genres) as (tokens, tags) pairs."""
    ensure_nltk_data()
    from nltk.corpus import brown

    pairs = (tokenize_tagged(s) for s in brown.tagged_sents())
    return tuple(p for p in pairs if len(p[0]) >= 2)


@lru_cache(maxsize=None)
def load_author_corpus(author: str) -> tuple[Sentence, ...]:
    """All Gutenberg books of one author, sentence-split and tokenized."""
    ensure_nltk_data()
    from nltk.corpus import gutenberg

    sentences = (tokenize(sent) for fileid in config.AUTHORS[author] for sent in split_sentences(gutenberg.raw(fileid)))
    return tuple(s for s in sentences if len(s) >= 2)


def split_dataset(items, seed: int = config.SEED) -> dict[str, list]:
    """Split by *sentence* into train / val / test so no test sentence is seen in training."""
    train, test = train_test_split(list(items), test_size=config.TEST_SIZE, random_state=seed)
    train, val = train_test_split(train, test_size=config.VAL_SIZE, random_state=seed)
    return {"train": train, "val": val, "test": test}


def load_general_splits(with_tags: bool = False) -> dict[str, list]:
    """Brown splits; with_tags=True keeps (tokens, tags) pairs (used by the HMM)."""
    splits = split_dataset(load_general_tagged())
    if with_tags:
        return splits
    return {name: [tokens for tokens, _ in pairs] for name, pairs in splits.items()}


def load_all_splits() -> dict[str, dict[str, list[Sentence]]]:
    """{"general": {"train": [...], "val": [...], "test": [...]}, "austen": {...}, ...}"""
    datasets = {"general": load_general_splits()}
    for author in config.AUTHORS:
        datasets[author] = split_dataset(load_author_corpus(author))
    return datasets

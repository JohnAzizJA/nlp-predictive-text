"""Dataset loading and train / validation / test splitting."""
import nltk
from sklearn.model_selection import train_test_split

from src import config
from src.preprocess import split_sentences, tokenize

_NLTK_PACKAGES = {"brown": "corpora/brown", "gutenberg": "corpora/gutenberg", "punkt_tab": "tokenizers/punkt_tab"}


def ensure_nltk_data() -> None:
    for pkg, path in _NLTK_PACKAGES.items():
        try:
            nltk.data.find(path)
        except LookupError:
            nltk.download(pkg, quiet=True)


def _keep(sentences, min_len: int = 2):
    return [s for s in sentences if len(s) >= min_len]


def load_general_corpus() -> list[list[str]]:
    """Brown corpus (~57k sentences, 15 genres) as tokenized sentences."""
    ensure_nltk_data()
    from nltk.corpus import brown

    return _keep(tokenize(" ".join(sent)) for sent in brown.sents())


def load_author_corpus(author: str) -> list[list[str]]:
    """All Gutenberg books of one author, sentence-split and tokenized."""
    ensure_nltk_data()
    from nltk.corpus import gutenberg

    sentences = []
    for fileid in config.AUTHORS[author]:
        for sent in split_sentences(gutenberg.raw(fileid)):
            sentences.append(tokenize(sent))
    return _keep(sentences)


def split_dataset(sentences, seed: int = config.SEED):
    """Split by *sentence* into train / val / test so no test sentence is seen in training."""
    train, test = train_test_split(sentences, test_size=config.TEST_SIZE, random_state=seed)
    train, val = train_test_split(train, test_size=config.VAL_SIZE, random_state=seed)
    return {"train": train, "val": val, "test": test}


def load_all_splits() -> dict:
    """{"general": {...splits}, "austen": {...}, ...}"""
    datasets = {"general": split_dataset(load_general_corpus())}
    for author in config.AUTHORS:
        datasets[author] = split_dataset(load_author_corpus(author))
    return datasets

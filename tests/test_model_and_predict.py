import numpy as np
import pytest

from src import config  # noqa: F401  (sets the Keras backend)

import keras

from src.evaluate import evaluate_model, frequency_baseline, top_classes
from src.model import build_model
from src.predict import Predictor
from src.preprocess import Vocabulary, make_sequences

CORPUS = [["the", "cat", "sat", "on", "the", "mat"], ["the", "dog", "sat", "on", "the", "log"]] * 30


@pytest.mark.parametrize("kind", ["lstm", "gru"])
def test_model_output_is_a_probability_distribution(kind):
    model = build_model(kind, vocab_size=50, seq_len=4, embed_dim=8, units=8)
    out = np.asarray(model.predict_on_batch(np.zeros((3, 4), dtype="int32")))
    assert out.shape == (3, 50)
    np.testing.assert_allclose(out.sum(axis=1), 1.0, rtol=1e-4)


def test_unknown_model_type_rejected():
    with pytest.raises(ValueError):
        build_model("transformer", vocab_size=10)


@pytest.fixture(scope="module")
def trained():
    """A tiny LSTM that memorises CORPUS - enough to test inference logic."""
    keras.utils.set_random_seed(0)
    vocab = Vocabulary.build(CORPUS, max_size=50)
    X, y = make_sequences(CORPUS, vocab, seq_len=5)
    model = build_model("lstm", len(vocab), seq_len=5, embed_dim=16, units=32, learning_rate=0.02)
    model.fit(X, y, epochs=40, batch_size=32, verbose=0)
    return Predictor(model, vocab, seq_len=5), X, y


def test_model_learns_tiny_corpus(trained):
    predictor, X, y = trained
    metrics = evaluate_model(predictor.model, X, y, k=3)
    assert metrics["accuracy"] > 0.6
    assert metrics["top3_accuracy"] >= metrics["accuracy"]
    assert metrics["perplexity"] < 5


def test_suggest_returns_k_ranked_words(trained):
    predictor, *_ = trained
    sugg = predictor.suggest("the cat sat ", k=3)
    assert len(sugg) == 3
    assert sugg[0][0] == "on"
    probs = [p for _, p in sugg]
    assert probs == sorted(probs, reverse=True)
    assert all(w not in ("<pad>", "<unk>", "<eos>") for w, _ in sugg)


def test_suggest_filters_by_partial_word(trained):
    predictor, *_ = trained
    sugg = predictor.suggest("the cat sat on the m")
    assert sugg and all(w.startswith("m") for w, _ in sugg)


def test_complete_finishes_sentence_and_stops_at_eos(trained):
    predictor, *_ = trained
    assert predictor.complete("the cat sat ").strip() == "on the mat"


def test_complete_finishes_partial_word(trained):
    predictor, *_ = trained
    assert predictor.complete("the cat sat o") == "n the mat"


def test_frequency_baseline_and_top_classes():
    y_train = np.array([1, 1, 1, 2, 2, 3])
    y_test = np.array([1, 2, 4, 1])
    r = frequency_baseline(y_train, y_test, k=2)
    assert r["accuracy"] == 0.5 and r["top2_accuracy"] == 0.75
    assert top_classes(y_train, 2) == [1, 2]

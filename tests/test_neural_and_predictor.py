import numpy as np
import pytest

from predictive_text import config  # noqa: F401  (sets the Keras backend)

import keras

from predictive_text.data.preprocessing import Vocabulary, make_sequences
from predictive_text.evaluation.metrics import evaluate_model, frequency_baseline, top_classes
from predictive_text.inference.predictor import Predictor
from predictive_text.models.neural import build_neural_model

CORPUS = [["the", "cat", "sat", "on", "the", "mat"], ["the", "dog", "sat", "on", "the", "log"]] * 30


SMALL = {
    "rnn": dict(embed_dim=8, units=8),
    "lstm": dict(embed_dim=8, units=8),
    "gru": dict(embed_dim=8, units=8),
    "transformer": dict(dim=8, heads=2, ff_dim=16, num_layers=1),
}


@pytest.mark.parametrize("kind", config.NEURAL_TYPES)
def test_model_output_is_a_probability_distribution(kind):
    model = build_neural_model(kind, vocab_size=50, seq_len=4, **SMALL[kind])
    out = np.asarray(model.predict_on_batch(np.zeros((3, 4), dtype="int32")))
    assert out.shape == (3, 50)
    np.testing.assert_allclose(out.sum(axis=1), 1.0, rtol=1e-4)


def test_unknown_model_type_rejected():
    with pytest.raises(ValueError):
        build_neural_model("bert", vocab_size=10)


@pytest.fixture(scope="module")
def trained():
    """A tiny LSTM that memorises CORPUS - enough to test inference logic."""
    keras.utils.set_random_seed(0)
    vocab = Vocabulary.build(CORPUS, max_size=50)
    X, y = make_sequences(CORPUS, vocab, seq_len=5)
    model = build_neural_model("lstm", len(vocab), seq_len=5, embed_dim=16, units=32, learning_rate=0.02)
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


def test_transformer_save_and_reload_gives_same_predictions(tmp_path):
    import predictive_text.models.layers  # noqa: F401  (registers custom layers)

    model = build_neural_model("transformer", vocab_size=30, seq_len=4, **SMALL["transformer"])
    x = np.array([[0, 0, 5, 7], [3, 4, 5, 6]], dtype="int32")
    path = tmp_path / "t.keras"
    model.save(path)
    reloaded = keras.models.load_model(path)
    np.testing.assert_allclose(np.asarray(model.predict_on_batch(x)), np.asarray(reloaded.predict_on_batch(x)), rtol=1e-5)


def test_transformer_prediction_depends_on_latest_word():
    """The last position attends to the whole window, so the newest word changes the prediction."""
    keras.utils.set_random_seed(1)
    model = build_neural_model("transformer", vocab_size=30, seq_len=4, **SMALL["transformer"])
    a = np.asarray(model.predict_on_batch(np.array([[1, 2, 3, 4]], dtype="int32")))
    b = np.asarray(model.predict_on_batch(np.array([[1, 2, 3, 9]], dtype="int32")))
    assert not np.allclose(a, b)

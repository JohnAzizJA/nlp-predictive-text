import numpy as np
import pytest

from predictive_text.data.preprocessing import Vocabulary, make_sequences
from predictive_text.evaluation.metrics import evaluate_model
from predictive_text.inference.predictor import Predictor
from predictive_text.models.hmm import EOS_TAG, HMMLanguageModel

TAGGED = [
    (["the", "cat", "sat", "on", "the", "mat"], ["AT", "NN", "VBD", "IN", "AT", "NN"]),
    (["the", "dog", "ran", "to", "the", "log"], ["AT", "NN", "VBD", "IN", "AT", "NN"]),
    (["a", "dog", "sat"], ["AT", "NN", "VBD"]),
] * 20
SENTS = [tokens for tokens, _ in TAGGED]


@pytest.fixture(scope="module")
def setup():
    vocab = Vocabulary.build(SENTS, max_size=50)
    hmm = HMMLanguageModel.fit_supervised(TAGGED, vocab, min_tag_count=1)
    return vocab, hmm


def test_parameters_are_probability_distributions(setup):
    _, hmm = setup
    np.testing.assert_allclose(hmm.pi.sum(), 1.0)
    np.testing.assert_allclose(hmm.A.sum(axis=1), 1.0)
    np.testing.assert_allclose(hmm.B.sum(axis=1), 1.0)
    assert hmm.tags[-1] == EOS_TAG and hmm.pi[hmm.eos_state] == 0


def test_predict_proba_is_a_distribution_without_pad(setup):
    vocab, hmm = setup
    X, _ = make_sequences(SENTS[:3], vocab, seq_len=4)
    p = hmm.predict_on_batch(X)
    assert p.shape == (len(X), len(vocab))
    np.testing.assert_allclose(p.sum(axis=1), 1.0, rtol=1e-5)
    assert np.all(p[:, vocab.pad_id] == 0)


def test_hmm_learns_tag_level_grammar(setup):
    vocab, hmm = setup
    predictor = Predictor(hmm, vocab, seq_len=4)
    # After a determiner the HMM must predict a noun, after a noun at sentence start a verb.
    assert predictor.suggest("the ", k=1)[0][0] in {"cat", "dog", "mat", "log"}
    assert predictor.suggest("the cat ", k=1)[0][0] in {"sat", "ran"}
    X, y = make_sequences(SENTS, vocab, seq_len=4)
    assert evaluate_model(hmm, X, y, k=3)["top3_accuracy"] > 0.5


def test_viterbi_recovers_tags(setup):
    vocab, hmm = setup
    assert hmm.most_likely_tags(["the", "dog", "sat"], vocab) == ["AT", "NN", "VBD"]


def test_adaptation_moves_towards_new_style_and_stays_normalised(setup):
    vocab, hmm = setup
    style = [["the", "dog", "ran"]] * 50
    personal = hmm.adapt(style, vocab, iterations=2, prior_weight=10, verbose=False)
    np.testing.assert_allclose(personal.A.sum(axis=1), 1.0)
    np.testing.assert_allclose(personal.B.sum(axis=1), 1.0)
    p_gen = hmm.predict_on_batch(np.array([[0, 0, vocab.stoi["the"], vocab.stoi["dog"]]]))[0]
    p_per = personal.predict_on_batch(np.array([[0, 0, vocab.stoi["the"], vocab.stoi["dog"]]]))[0]
    assert p_per[vocab.stoi["ran"]] > p_gen[vocab.stoi["ran"]]


def test_save_load_roundtrip(setup, tmp_path):
    vocab, hmm = setup
    hmm.save(tmp_path / "h.npz")
    loaded = HMMLanguageModel.load(tmp_path / "h.npz")
    assert loaded.tags == hmm.tags
    x = np.array([[0, 0, vocab.stoi["the"], vocab.stoi["cat"]]])
    np.testing.assert_allclose(loaded.predict_on_batch(x), hmm.predict_on_batch(x), rtol=1e-5)

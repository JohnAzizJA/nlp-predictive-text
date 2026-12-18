import numpy as np

from predictive_text.data.corpora import simplify_brown_tag, split_dataset, tokenize_tagged
from predictive_text.data.preprocessing import (
    EOS,
    PAD,
    UNK,
    Vocabulary,
    clean_text,
    encode_context,
    make_sequences,
    tokenize,
)


def test_clean_text_lowercases_and_removes_brackets():
    assert clean_text("[Emma by Jane Austen 1816]  Hello   WORLD") == "hello world"


def test_tokenize_keeps_apostrophes_and_drops_punctuation():
    assert tokenize("Don't stop, Mr. Smith! 42 times.") == ["don't", "stop", "mr", "smith", "times"]


def test_tokenize_normalises_curly_quotes():
    assert tokenize("It’s fine") == ["it's", "fine"]


def test_vocabulary_special_tokens_and_unknowns():
    vocab = Vocabulary.build([["a", "b", "a"], ["a", "c"]], max_size=10)
    assert vocab.itos[:3] == [PAD, UNK, EOS]
    assert vocab.itos[3] == "a"  # most frequent word first
    assert vocab.encode(["a", "zzz"]) == [vocab.stoi["a"], vocab.unk_id]
    assert vocab.decode(vocab.encode(["b", "c"])) == ["b", "c"]


def test_vocabulary_respects_max_size_and_min_freq():
    sents = [["x"] * 5 + ["y"] * 3 + ["z"]]
    assert len(Vocabulary.build(sents, max_size=5)) == 5
    assert "z" not in Vocabulary.build(sents, max_size=10, min_freq=2)


def test_vocabulary_save_load_roundtrip(tmp_path):
    vocab = Vocabulary.build([["hello", "world"]], max_size=10)
    vocab.save(tmp_path / "v.json")
    assert Vocabulary.load(tmp_path / "v.json").itos == vocab.itos


def test_make_sequences_sliding_window_with_padding_and_eos():
    vocab = Vocabulary(["i", "like", "nlp"])
    X, y = make_sequences([["i", "like", "nlp"]], vocab, seq_len=2)
    p, i, like, nlp, eos = vocab.pad_id, vocab.stoi["i"], vocab.stoi["like"], vocab.stoi["nlp"], vocab.eos_id
    assert X.tolist() == [[p, p], [p, i], [i, like], [like, nlp]]
    assert y.tolist() == [i, like, nlp, eos]
    assert X.dtype == np.int32


def test_make_sequences_skips_unknown_targets():
    vocab = Vocabulary(["i", "like"])
    _X, y = make_sequences([["i", "like", "rareword"]], vocab, seq_len=3)
    assert vocab.unk_id not in y.tolist()
    assert len(y) == 3  # i, like, <eos>


def test_encode_context_truncates_and_pads():
    vocab = Vocabulary(["a", "b", "c"])
    assert encode_context(["a"], vocab, 3).tolist() == [[0, 0, vocab.stoi["a"]]]
    assert encode_context(["a", "b", "c", "a"], vocab, 2).tolist() == [[vocab.stoi["c"], vocab.stoi["a"]]]


def test_split_is_disjoint_complete_and_deterministic():
    sents = [[f"w{i}"] for i in range(1000)]
    s1, s2 = split_dataset(sents), split_dataset(sents)
    assert s1 == s2
    keys = [{tuple(x) for x in s1[k]} for k in ("train", "val", "test")]
    assert sum(map(len, keys)) == 1000
    assert not (keys[0] & keys[2]) and not (keys[1] & keys[2]) and not (keys[0] & keys[1])
    assert len(s1["test"]) == 200


def test_brown_tags_are_simplified_and_aligned_with_tokens():
    assert simplify_brown_tag("NN-TL") == "NN" and simplify_brown_tag("FW-NN") == "FW" and simplify_brown_tag("--") == "--"
    tokens, tags = tokenize_tagged([("The", "AT"), ("well-known", "JJ"), (",", ","), ("1960", "CD"), ("Mr.", "NP-TL")])
    assert tokens == ["the", "well", "known", "mr"]
    assert tags == ["AT", "JJ", "JJ", "NP"]

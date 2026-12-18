"""Inference: next-word suggestions, word completion and sentence completion.

Works with any model family (HMM, RNN, LSTM, GRU, Transformer): it only needs
`model.predict_on_batch(context_ids)` to return next-word probabilities.
"""
import itertools
import re

import numpy as np

from predictive_text import config
from predictive_text.data.preprocessing import EOS, PAD, UNK, Vocabulary, encode_context, tokenize
from predictive_text.models import load_model

_ENDS_IN_WORD = re.compile(r"[A-Za-z']$")


class Predictor:
    def __init__(self, model, vocab: Vocabulary, seq_len: int = config.SEQ_LEN):
        self.model = model
        self.vocab = vocab
        self.seq_len = seq_len
        # Words the user should never be offered.
        self._blocked = np.array([vocab.stoi[PAD], vocab.stoi[UNK]])

    @classmethod
    def load(cls, kind: str = "lstm", style: str = "general") -> "Predictor":
        vocab = Vocabulary.load(config.MODELS_DIR / "vocab.json")
        return cls(load_model(kind, style), vocab)

    # ------------------------------------------------------------------ helpers
    def next_word_probs(self, context_tokens: list[str]) -> np.ndarray:
        """Probability distribution over the vocabulary for the next word."""
        x = encode_context(context_tokens, self.vocab, self.seq_len)
        probs = np.asarray(self.model.predict_on_batch(x))[0].astype(np.float64)
        probs[self._blocked] = 0.0
        return probs

    @staticmethod
    def _split_prompt(text: str):
        """('the old ma' ) -> (['the', 'old'], 'ma'); a trailing space means no partial word."""
        tokens = tokenize(text)
        if tokens and _ENDS_IN_WORD.search(text):
            return tokens[:-1], tokens[-1]
        return tokens, ""

    # --------------------------------------------------------------- public API
    def suggest(self, text: str, k: int = config.TOP_K) -> list[tuple[str, float]]:
        """Top-k next words. If the prompt ends mid-word, only words with that prefix are offered."""
        context, prefix = self._split_prompt(text)
        probs = self.next_word_probs(context)
        probs[self.vocab.eos_id] = 0.0
        if prefix:
            mask = np.array([w.startswith(prefix) for w in self.vocab.itos])
            probs = np.where(mask, probs, 0.0)
        order = np.argsort(probs)[::-1][:k]
        return [(self.vocab.itos[i], float(probs[i])) for i in order if probs[i] > 0]

    def complete(self, text: str, max_words: int = 12) -> str:
        """Greedy sentence completion: keep adding the most likely word until <eos> or max_words.

        Returns only the newly generated text (the part to append to the prompt).
        """
        context, prefix = self._split_prompt(text)
        head = ""  # rest of the word currently being typed
        if prefix:
            best = self.suggest(text, k=1)
            word = best[0][0] if best else prefix
            head = word[len(prefix):]
            context = [*context, word]

        words = []
        for _ in range(max_words):
            probs = self.next_word_probs(context)
            if not words:  # always propose at least one word
                probs[self.vocab.eos_id] = 0.0
            if context:
                # Block any word that would repeat a word pair already in the text
                # (stops greedy loops such as "i am sure i am sure ...").
                last = context[-1]
                seen_after_last = {b for a, b in itertools.pairwise(context) if a == last} | {last}
                for w in seen_after_last:
                    if w in self.vocab.stoi:
                        probs[self.vocab.stoi[w]] = 0.0
            nxt = int(np.argmax(probs))
            if self.vocab.itos[nxt] == EOS:
                break
            words.append(self.vocab.itos[nxt])
            context = [*context, self.vocab.itos[nxt]]

        tail = " ".join(words)
        if not tail:
            return head
        if not text or text[-1].isspace():
            return tail
        return f"{head} {tail}"

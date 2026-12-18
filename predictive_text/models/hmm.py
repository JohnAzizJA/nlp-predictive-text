"""Hidden Markov Model language model.

Hidden states are part-of-speech tags, observations are words:

    P(w_1..w_T) = sum over tag paths  pi(s_1) B(s_1, w_1)  prod_t A(s_{t-1}, s_t) B(s_t, w_t)

* General model  - supervised maximum-likelihood estimation on the POS-tagged Brown corpus
                   (counts + add-k smoothing).
* Personal model - the Gutenberg author texts have no tags, so the general HMM is adapted with
                   Baum-Welch (EM, forward-backward) using the general parameters as a Dirichlet
                   prior (MAP adaptation). The tags stay interpretable, only the probabilities move
                   towards the author's style.
* Prediction     - the forward algorithm gives the belief over the tag of the last typed word;
                   P(next word) = sum_s' P(w | s') sum_s P(s' | s) alpha(s).

The model exposes `predict_on_batch(X)` like a Keras model, so evaluation and the Predictor
treat all five model families the same way.
"""
from collections import Counter
from pathlib import Path

import numpy as np

from predictive_text import config
from predictive_text.data.preprocessing import Vocabulary

EOS_TAG = "<EOS>"
RARE_TAG = "X"


class HMMLanguageModel:
    def __init__(self, tags: list[str], pi, A, B, prior, pad_id: int, eos_id: int):
        self.tags = list(tags)
        self.pi = np.asarray(pi, dtype=np.float64)        # (S,)   P(first tag)
        self.A = np.asarray(A, dtype=np.float64)          # (S, S) P(next tag | tag)
        self.B = np.asarray(B, dtype=np.float64)          # (S, V) P(word | tag)
        self.prior = np.asarray(prior, dtype=np.float64)  # (S,)   tag marginal, for windows that start mid-sentence
        self.pad_id, self.eos_id = int(pad_id), int(eos_id)

    # ------------------------------------------------------------------ basics
    @property
    def n_states(self) -> int:
        return len(self.tags)

    @property
    def eos_state(self) -> int:
        return self.tags.index(EOS_TAG)

    def summary(self) -> str:
        top = ", ".join(self.tags[i] for i in np.argsort(self.prior)[::-1][:10])
        return f"HMM language model: {self.n_states} hidden states (POS tags), vocabulary {self.B.shape[1]:,}; most frequent: {top}"

    # -------------------------------------------------------------- training
    @classmethod
    def fit_supervised(
        cls,
        tagged_sentences,
        vocab: Vocabulary,
        min_tag_count: int = config.HMM_MIN_TAG_COUNT,
        transition_smoothing: float = config.HMM_TRANSITION_SMOOTHING,
        emission_smoothing: float = config.HMM_EMISSION_SMOOTHING,
    ) -> "HMMLanguageModel":
        """MLE from (tokens, tags) sentences. Each sentence ends in <eos>, emitted by the <EOS> state."""
        tag_counts = Counter(t for _, tags in tagged_sentences for t in tags)
        kept = sorted(t for t, c in tag_counts.items() if c >= min_tag_count)
        tags = kept + ([RARE_TAG] if any(c < min_tag_count for c in tag_counts.values()) else []) + [EOS_TAG]
        index = {t: i for i, t in enumerate(tags)}
        S, V, eos_state = len(tags), len(vocab), index[EOS_TAG]

        pi_c, A_c, B_c = np.zeros(S), np.zeros((S, S)), np.zeros((S, V))
        for tokens, sent_tags in tagged_sentences:
            states = [index.get(t, index.get(RARE_TAG)) for t in sent_tags] + [eos_state]
            words = [*vocab.encode(tokens), vocab.eos_id]
            pi_c[states[0]] += 1
            np.add.at(A_c, (states[:-1], states[1:]), 1)
            np.add.at(B_c, (states, words), 1)

        model = cls(tags, pi_c, A_c, B_c, B_c.sum(axis=1), vocab.pad_id, vocab.eos_id)
        model._normalise(pi_c, A_c, B_c, B_c.sum(axis=1), transition_smoothing, emission_smoothing)
        return model

    def adapt(
        self,
        sentences,
        vocab: Vocabulary,
        iterations: int = config.HMM_EM_ITERATIONS,
        prior_weight: float = config.HMM_PRIOR_WEIGHT,
        verbose: bool = True,
    ) -> "HMMLanguageModel":
        """MAP Baum-Welch on untagged sentences; returns a new, personalised HMM."""
        general = (self.pi.copy(), self.A.copy(), self.B.copy(), self.prior.copy())
        model = HMMLanguageModel(self.tags, *general, self.pad_id, self.eos_id)
        observations = [np.asarray([*vocab.encode(s), vocab.eos_id]) for s in sentences if s]
        for it in range(iterations):
            pi_e, A_e, B_e, log_lik = model._expected_counts(observations)
            # Dirichlet prior = prior_weight pseudo-observations distributed like the general model
            model._normalise(
                pi_e + prior_weight * general[0],
                A_e + prior_weight * general[1],
                B_e + prior_weight * general[2],
                B_e.sum(axis=1) + prior_weight * general[3] / general[3].sum(),
                0.0, 0.0,
            )
            if verbose:
                n_tok = sum(len(o) for o in observations)
                print(f"  Baum-Welch iteration {it + 1}/{iterations}: train perplexity {np.exp(-log_lik / n_tok):.1f}")
        return model

    def _normalise(self, pi_c, A_c, B_c, state_c, transition_smoothing, emission_smoothing):
        eos = self.eos_state
        pi_c = pi_c + transition_smoothing
        pi_c[eos] = 0.0  # a sentence cannot be empty
        A_c = A_c + transition_smoothing
        A_c[:, eos] = np.maximum(A_c[:, eos], 1e-9)
        B_c = B_c + emission_smoothing
        B_c[:, [self.pad_id, self.eos_id]] = 0.0  # <pad> is never emitted, <eos> only by the <EOS> state
        B_c[eos] = 0.0
        B_c[eos, self.eos_id] = 1.0
        self.pi = pi_c / pi_c.sum()
        self.A = A_c / A_c.sum(axis=1, keepdims=True)
        self.A[eos] = self.pi  # after a sentence ends, a new one starts
        self.B = B_c / B_c.sum(axis=1, keepdims=True)
        prior = np.asarray(state_c, dtype=np.float64).copy()
        prior[eos] = 0.0
        self.prior = prior / prior.sum()

    def _expected_counts(self, observations):
        """E-step: forward-backward (scaled) over every sentence."""
        S = self.n_states
        pi_e, A_e, B_e_T = np.zeros(S), np.zeros((S, S)), np.zeros((self.B.shape[1], S))
        log_lik = 0.0
        for obs in observations:
            T = len(obs)
            emit = self.B[:, obs].T  # (T, S)
            alpha, scale = np.empty((T, S)), np.empty(T)
            a = self.pi * emit[0]
            for t in range(T):
                if t:
                    a = (a @ self.A) * emit[t]
                scale[t] = a.sum()
                a = a / scale[t]
                alpha[t] = a
            beta = np.empty((T, S))
            b = np.ones(S)
            beta[-1] = b
            for t in range(T - 2, -1, -1):
                b = self.A @ (emit[t + 1] * b) / scale[t + 1]
                beta[t] = b
            gamma = alpha * beta
            gamma /= gamma.sum(axis=1, keepdims=True)
            pi_e += gamma[0]
            if T > 1:
                A_e += self.A * (alpha[:-1].T @ (emit[1:] * beta[1:] / scale[1:, None]))
            np.add.at(B_e_T, obs, gamma)
            log_lik += np.log(scale).sum()
        return pi_e, A_e, B_e_T.T, log_lik

    # ------------------------------------------------------------- prediction
    def predict_proba(self, X, batch: int = 2048) -> np.ndarray:
        """Next-word distribution for each left-padded context window, shape (n, V)."""
        X = np.asarray(X)
        if len(X) > batch:
            return np.concatenate([self.predict_proba(X[i : i + batch], batch) for i in range(0, len(X), batch)])
        n, L = X.shape
        starts_sentence = (X[:, 0] == self.pad_id)[:, None]
        init = np.where(starts_sentence, self.pi, self.prior)
        alpha, started = np.zeros((n, self.n_states)), np.zeros(n, dtype=bool)
        for t in range(L):
            real = X[:, t] != self.pad_id
            if not real.any():
                continue
            emit = self.B[:, X[:, t]].T
            new, cont = real & ~started, real & started
            alpha[new] = init[new] * emit[new]
            alpha[cont] = (alpha[cont] @ self.A) * emit[cont]
            alpha[real] /= alpha[real].sum(axis=1, keepdims=True)
            started |= real
        next_state = np.where(started[:, None], alpha @ self.A, self.pi)
        return (next_state @ self.B).astype(np.float32)

    predict_on_batch = predict_proba  # same call as a Keras model

    def most_likely_tags(self, tokens: list[str], vocab: Vocabulary) -> list[str]:
        """Viterbi decoding: the most probable tag sequence for a sentence (for inspection / demo)."""
        obs = vocab.encode(tokens)
        if not obs:
            return []
        with np.errstate(divide="ignore"):
            logA, logB, logpi = np.log(self.A), np.log(self.B), np.log(self.pi)
        delta, back = logpi + logB[:, obs[0]], []
        for w in obs[1:]:
            scores = delta[:, None] + logA
            back.append(scores.argmax(axis=0))
            delta = scores.max(axis=0) + logB[:, w]
        path = [int(delta.argmax())]
        for bp in reversed(back):
            path.append(int(bp[path[-1]]))
        return [self.tags[s] for s in reversed(path)]

    # ---------------------------------------------------------------- storage
    def save(self, path) -> None:
        np.savez_compressed(path, tags=np.array(self.tags), pi=self.pi, A=self.A, B=self.B.astype(np.float32),
                            prior=self.prior, ids=np.array([self.pad_id, self.eos_id]))

    @classmethod
    def load(cls, path) -> "HMMLanguageModel":
        with np.load(Path(path)) as f:
            return cls(f["tags"].tolist(), f["pi"], f["A"], f["B"], f["prior"], *f["ids"].tolist())

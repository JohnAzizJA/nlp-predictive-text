"""Test-set metrics shared by every model family."""
from collections import Counter

import numpy as np
from sklearn.metrics import precision_recall_fscore_support

from predictive_text import config


def evaluate_model(model, X, y, k: int = config.TOP_K, batch: int = 4096) -> dict:
    """Top-1 / top-k accuracy and perplexity.

    Predictions are streamed in chunks: a full (n x vocab) probability matrix would not fit in memory.
    `model` is anything with `predict_on_batch(X) -> probabilities` (Keras models and the HMM).
    """
    preds, nll, topk_hits = [], 0.0, 0
    for i in range(0, len(X), batch):
        p = np.asarray(model.predict_on_batch(X[i : i + batch]), dtype=np.float64)
        yt = y[i : i + batch]
        preds.append(p.argmax(axis=1))
        nll += -np.log(np.clip(p[np.arange(len(yt)), yt], 1e-12, None)).sum()
        topk = np.argpartition(p, -k, axis=1)[:, -k:]
        topk_hits += (topk == yt[:, None]).any(axis=1).sum()
    y_pred = np.concatenate(preds)
    return {
        "n": len(y),
        "accuracy": float((y_pred == y).mean()),
        f"top{k}_accuracy": float(topk_hits / len(y)),
        "perplexity": float(np.exp(nll / len(y))),
        "y_pred": y_pred,
    }


def frequency_baseline(y_train, y_test, k: int = config.TOP_K) -> dict:
    """Always predict the k most frequent training words (sanity-check baseline)."""
    top = [w for w, _ in Counter(y_train.tolist()).most_common(k)]
    return {
        "n": len(y_test),
        "accuracy": float((y_test == top[0]).mean()),
        f"top{k}_accuracy": float(np.isin(y_test, top).mean()),
        "perplexity": float("nan"),
    }


def top_classes(y, n: int) -> list[int]:
    """The n most frequent word ids in y."""
    return [c for c, _ in Counter(y.tolist()).most_common(n)]


def macro_prf(y_true, y_pred, labels) -> dict:
    """Macro precision / recall / F1 over the given (most frequent) words."""
    p, r, f, _ = precision_recall_fscore_support(y_true, y_pred, labels=labels, average="macro", zero_division=0)
    return {"macro_precision": float(p), "macro_recall": float(r), "macro_f1": float(f)}

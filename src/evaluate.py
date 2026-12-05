"""Evaluate all trained models on the held-out TEST sets and produce figures.

Outputs (in results/):
    metrics.csv / metrics.md               accuracy, top-3 accuracy, perplexity, macro P/R/F1
    confusion_<model>_on_<test>.png        confusion matrices (most frequent words)
    classification_report_<...>.txt        per-word precision / recall / F1
    accuracy_comparison.png                general vs personalised, per author
    perplexity_comparison.png
    training_curves.png
    examples.md                            sample completions per model

Usage:  python -m src.evaluate
"""
import json
from collections import Counter

from src import config

import keras
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix, precision_recall_fscore_support

from src.data import load_all_splits
from src.model import model_path
from src.predict import Predictor
from src.preprocess import Vocabulary, make_sequences

# Validated categorical palette (dataviz skill, light mode): slot 1 blue, slot 2 orange.
GENERAL_COLOR, PERSONAL_COLOR, BASELINE_COLOR = "#257de0", "#f47230", "#9c9c9c"
TEXT, TEXT_2, GRID = "#191919", "#666666", "#e7e7e7"

EXAMPLE_PROMPTS = [
    "i do not think that",
    "she was very",
    "what is the",
    "the man in the",
    "my lord i",
    "it was a",
]


# ----------------------------------------------------------------- evaluation
def evaluate_model(model, X, y, k: int = config.TOP_K, batch: int = 4096) -> dict:
    """Stream predictions in chunks (a full prob matrix would not fit in memory)."""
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
    return [c for c, _ in Counter(y.tolist()).most_common(n)]


def macro_prf(y_true, y_pred, labels) -> dict:
    p, r, f, _ = precision_recall_fscore_support(y_true, y_pred, labels=labels, average="macro", zero_division=0)
    return {"macro_precision": p, "macro_recall": r, "macro_f1": f}


# -------------------------------------------------------------------- figures
def _style_axes(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#c2c2c2")
    ax.tick_params(colors=TEXT_2)
    ax.yaxis.label.set_color(TEXT_2)
    ax.xaxis.label.set_color(TEXT_2)


def plot_confusion(y_true, y_pred, labels, vocab, title, path):
    """Rows = true word (top-N most frequent), columns = predicted word; anything else -> 'other'."""
    mask = np.isin(y_true, labels)
    yt, yp = y_true[mask], y_pred[mask].copy()
    other = -1
    yp[~np.isin(yp, labels)] = other
    cm = confusion_matrix(yt, yp, labels=labels + [other])[:-1]  # drop the 'other' true row (empty)
    cm_norm = cm / cm.sum(axis=1, keepdims=True).clip(min=1)
    names = vocab.decode(labels)
    fig, ax = plt.subplots(figsize=(10, 8.5))
    sns.heatmap(
        cm_norm, ax=ax, cmap="Blues", vmin=0, vmax=1, annot=True, fmt=".2f", annot_kws={"size": 7},
        xticklabels=names + ["other"], yticklabels=names, cbar_kws={"label": "share of true word (row-normalised)"},
        linewidths=0.5, linecolor="white",
    )
    ax.set_xlabel("Predicted next word")
    ax.set_ylabel("True next word")
    ax.set_title(title, color=TEXT, loc="left")
    plt.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_comparison(df: pd.DataFrame, metric: str, ylabel: str, path, fmt: str):
    """Grouped bars: per author, general vs personalised model, one panel per model type."""
    authors = list(config.AUTHORS)
    kinds = [k for k in config.MODEL_TYPES if k in set(df["model_type"])]
    fig, axes = plt.subplots(1, len(kinds), figsize=(6 * len(kinds), 4.2), sharey=True, squeeze=False)
    width = 0.38
    for ax, kind in zip(axes[0], kinds):
        sub = df[(df.model_type == kind) & (df.tested_on.isin(authors))]
        gen = [sub[(sub.trained_on == "general") & (sub.tested_on == a)][metric].iloc[0] for a in authors]
        per = [sub[(sub.trained_on == a) & (sub.tested_on == a)][metric].iloc[0] for a in authors]
        x = np.arange(len(authors))
        b1 = ax.bar(x - width / 2 - 0.01, gen, width, color=GENERAL_COLOR, label="General (Brown only)")
        b2 = ax.bar(x + width / 2 + 0.01, per, width, color=PERSONAL_COLOR, label="Personalised (fine-tuned)")
        for bars in (b1, b2):
            ax.bar_label(bars, fmt=fmt, padding=2, fontsize=8, color=TEXT)
        ax.set_xticks(x, [a.capitalize() for a in authors])
        ax.set_title(kind.upper(), color=TEXT, loc="left")
        ax.grid(axis="y", color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        _style_axes(ax)
    axes[0][0].set_ylabel(ylabel)
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, labelcolor=TEXT_2, loc="upper center", ncol=2)
    plt.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_training_curves(histories: dict, path):
    kinds = [k for k in config.MODEL_TYPES if f"{k}_general" in histories]
    if not kinds:
        return
    fig, axes = plt.subplots(1, len(kinds), figsize=(6 * len(kinds), 4), squeeze=False)
    for ax, kind in zip(axes[0], kinds):
        h = histories[f"{kind}_general"]
        ep = np.arange(1, len(h["loss"]) + 1)
        ax.plot(ep, h["loss"], color=GENERAL_COLOR, linewidth=2, marker="o", markersize=5, label="train loss")
        ax.plot(ep, h["val_loss"], color=PERSONAL_COLOR, linewidth=2, marker="s", markersize=5, label="validation loss")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Cross-entropy loss")
        ax.set_title(f"{kind.upper()} - general model on Brown", color=TEXT, loc="left")
        ax.grid(axis="y", color=GRID, linewidth=0.8)
        ax.legend(frameon=False, labelcolor=TEXT_2)
        _style_axes(ax)
    plt.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


# ----------------------------------------------------------------------- main
def main():
    out = config.RESULTS_DIR
    out.mkdir(exist_ok=True)
    vocab = Vocabulary.load(config.MODELS_DIR / "vocab.json")
    print("Rebuilding the same train/test splits ...")
    datasets = load_all_splits()
    arrays = {
        name: {s: make_sequences(ds[s], vocab, config.SEQ_LEN) for s in ("train", "test")}
        for name, ds in datasets.items()
    }
    test_sets = ["general"] + list(config.AUTHORS)
    kinds = [k for k in config.MODEL_TYPES if model_path(k, "general").exists()]

    rows = []
    # Baseline: most-frequent-words predictor
    y_gen_train = arrays["general"]["train"][1]
    for test in test_sets:
        r = frequency_baseline(y_gen_train, arrays[test]["test"][1])
        rows.append({"model_type": "baseline", "trained_on": "general", "tested_on": test, **r})

    for kind in kinds:
        for style in ["general"] + list(config.AUTHORS):
            path = model_path(kind, style)
            if not path.exists():
                continue
            model = keras.models.load_model(path)
            # general model is tested everywhere; a personalised model only on its own author
            for test in test_sets if style == "general" else [style]:
                X, y = arrays[test]["test"]
                r = evaluate_model(model, X, y)
                labels = top_classes(y, config.CONFUSION_TOP_N)
                y_pred = r.pop("y_pred")
                rows.append({"model_type": kind, "trained_on": style, "tested_on": test, **r, **macro_prf(y, y_pred, labels)})
                print(f"{kind:5s} trained_on={style:12s} tested_on={test:12s} acc={r['accuracy']:.3f} "
                      f"top{config.TOP_K}={r[f'top{config.TOP_K}_accuracy']:.3f} ppl={r['perplexity']:.1f}")

                if style == test:  # confusion matrix + per-word report for matching model/test pairs
                    tag = f"{kind}_{style}_on_{test}"
                    plot_confusion(y, y_pred, labels, vocab,
                                   f"{kind.upper()} ({style}) - confusion matrix, {config.CONFUSION_TOP_N} most frequent words, {test} test set",
                                   out / f"confusion_{tag}.png")
                    report = classification_report(y, y_pred, labels=labels, target_names=vocab.decode(labels), zero_division=0, digits=3)
                    (out / f"classification_report_{tag}.txt").write_text(report)

    df = pd.DataFrame(rows)
    df.to_csv(out / "metrics.csv", index=False)
    (out / "metrics.md").write_text(df.to_markdown(index=False, floatfmt=".3f"))
    print("\n", df.to_string(index=False, float_format=lambda v: f"{v:.3f}"))

    k = config.TOP_K
    plot_comparison(df, "accuracy", "Top-1 accuracy (test set)", out / "accuracy_comparison.png", "%.3f")
    plot_comparison(df, f"top{k}_accuracy", f"Top-{k} accuracy (test set)", out / f"top{k}_accuracy_comparison.png", "%.3f")
    plot_comparison(df, "perplexity", "Perplexity (test set, lower is better)", out / "perplexity_comparison.png", "%.0f")

    hist_file = out / "histories.json"
    if hist_file.exists():
        plot_training_curves(json.loads(hist_file.read_text()), out / "training_curves.png")

    # Qualitative examples: same prompt, different styles
    lines = ["# Example completions (greedy decoding)\n"]
    for kind in kinds:
        predictors = {s: Predictor(keras.models.load_model(model_path(kind, s)), vocab)
                      for s in ["general"] + list(config.AUTHORS) if model_path(kind, s).exists()}
        lines.append(f"\n## {kind.upper()}\n")
        lines.append("| Prompt | " + " | ".join(predictors) + " |")
        lines.append("|---" * (len(predictors) + 1) + "|")
        for prompt in EXAMPLE_PROMPTS:
            cells = [f"... {p.complete(prompt + ' ')}" for p in predictors.values()]
            lines.append(f"| *{prompt}* | " + " | ".join(cells) + " |")
    (out / "examples.md").write_text("\n".join(lines), encoding="utf-8")
    print("\nResults written to", out)


if __name__ == "__main__":
    main()

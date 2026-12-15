"""Figures for the evaluation report (matplotlib, saved as PNG).

Colour follows the model family everywhere (validated categorical palette, fixed order);
the frequency baseline is neutral grey. Values are printed on the bars and every number is
also in results/metrics/metrics.md, so colour never carries information alone.
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import confusion_matrix

from predictive_text import config
from predictive_text.models import MODEL_LABELS

FAMILY_COLORS = {"hmm": "#257de0", "rnn": "#f47230", "lstm": "#00b894", "gru": "#f2a600", "transformer": "#ee7fac"}
BASELINE_COLOR = "#9c9c9c"
GENERAL_COLOR, PERSONAL_COLOR = "#257de0", "#f47230"
TEXT, TEXT_2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
TEST_LABELS = {"general": "Brown\n(general models)", **{a: f"{a.capitalize()}\n(personalised models)" for a in config.AUTHORS}}


def _style_axes(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)
    ax.tick_params(colors=TEXT_2)
    ax.yaxis.label.set_color(TEXT_2)
    ax.xaxis.label.set_color(TEXT_2)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def _save(fig, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)


def _row(df, kind, trained_on, tested_on, metric):
    sel = df[(df.model_type == kind) & (df.trained_on == trained_on) & (df.tested_on == tested_on)]
    return float(sel[metric].iloc[0]) if len(sel) else np.nan


def plot_model_comparison(df: pd.DataFrame, metric: str, ylabel: str, path, fmt: str, log: bool = False):
    """All model families side by side on every test set (the best model of each family for that set)."""
    tests = ["general", *config.AUTHORS]
    kinds = [k for k in config.MODEL_TYPES if k in set(df.model_type)]
    series = [("baseline", "Frequency baseline", BASELINE_COLOR)] if not log else []
    series += [(k, MODEL_LABELS[k], FAMILY_COLORS[k]) for k in kinds]
    width = 0.8 / len(series)
    x = np.arange(len(tests))
    fig, ax = plt.subplots(figsize=(12, 4.6))
    for i, (kind, label, color) in enumerate(series):
        values = [_row(df, kind, "general" if kind == "baseline" else t, t, metric) for t in tests]
        bars = ax.bar(x + (i - (len(series) - 1) / 2) * width, values, width * 0.92, color=color, label=label)
        ax.bar_label(bars, fmt=fmt, padding=2, fontsize=6.5, color=TEXT_2, rotation=90 if log else 0)
    ax.set_xticks(x, [TEST_LABELS[t] for t in tests])
    ax.set_ylabel(ylabel)
    if log:
        ax.set_yscale("log")
    _style_axes(ax)
    ax.legend(frameon=False, labelcolor=TEXT_2, ncol=len(series), loc="upper center", bbox_to_anchor=(0.5, 1.13))
    _save(fig, path)


def plot_personalisation(df: pd.DataFrame, metric: str, ylabel: str, path, fmt: str, log: bool = False):
    """Small multiples, one panel per family: general model vs personalised model on each author."""
    authors = list(config.AUTHORS)
    kinds = [k for k in config.MODEL_TYPES if k in set(df.model_type)]
    fig, axes = plt.subplots(1, len(kinds), figsize=(3.6 * len(kinds), 4), sharey=True, squeeze=False)
    width, x = 0.38, np.arange(len(authors))
    for ax, kind in zip(axes[0], kinds, strict=False):
        gen = [_row(df, kind, "general", a, metric) for a in authors]
        per = [_row(df, kind, a, a, metric) for a in authors]
        b1 = ax.bar(x - width / 2 - 0.01, gen, width, color=GENERAL_COLOR, label="General (Brown only)")
        b2 = ax.bar(x + width / 2 + 0.01, per, width, color=PERSONAL_COLOR, label="Personalised")
        for bars in (b1, b2):
            ax.bar_label(bars, fmt=fmt, padding=2, fontsize=7, color=TEXT_2)
        ax.set_xticks(x, [a.capitalize() for a in authors])
        ax.set_title(MODEL_LABELS[kind], color=TEXT, loc="left")
        if log:
            ax.set_yscale("log")
        _style_axes(ax)
    axes[0][0].set_ylabel(ylabel)
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, labelcolor=TEXT_2, loc="upper center", ncol=2)
    plt.tight_layout(rect=(0, 0, 1, 0.9))
    _save(fig, path)


def plot_training_curves(histories: dict, path):
    """Train vs validation loss per epoch for each neural general model."""
    kinds = [k for k in config.NEURAL_TYPES if "loss" in histories.get(f"{k}_general", {})]
    if not kinds:
        return
    fig, axes = plt.subplots(1, len(kinds), figsize=(4.2 * len(kinds), 3.8), sharey=True, squeeze=False)
    for ax, kind in zip(axes[0], kinds, strict=False):
        h = histories[f"{kind}_general"]
        ep = np.arange(1, len(h["loss"]) + 1)
        ax.plot(ep, h["loss"], color=GENERAL_COLOR, linewidth=2, marker="o", markersize=5, label="train loss")
        ax.plot(ep, h["val_loss"], color=PERSONAL_COLOR, linewidth=2, marker="s", markersize=5, label="validation loss")
        ax.set_xlabel("Epoch")
        ax.set_title(f"{MODEL_LABELS[kind]} on Brown", color=TEXT, loc="left")
        _style_axes(ax)
    axes[0][0].set_ylabel("Cross-entropy loss")
    axes[0][0].legend(frameon=False, labelcolor=TEXT_2)
    plt.tight_layout()
    _save(fig, path)


def plot_confusion(y_true, y_pred, labels, vocab, title, path):
    """Rows = true word (top-N most frequent), columns = predicted word; anything else -> 'other'."""
    mask = np.isin(y_true, labels)
    yt, yp = y_true[mask], y_pred[mask].copy()
    other = -1
    yp[~np.isin(yp, labels)] = other
    cm = confusion_matrix(yt, yp, labels=[*labels, other])[:-1]  # drop the 'other' true row (empty)
    cm_norm = cm / cm.sum(axis=1, keepdims=True).clip(min=1)
    names = vocab.decode(labels)
    fig, ax = plt.subplots(figsize=(10, 8.5))
    sns.heatmap(
        cm_norm, ax=ax, cmap="Blues", vmin=0, vmax=1, annot=True, fmt=".2f", annot_kws={"size": 7},
        xticklabels=[*names, "other"], yticklabels=names, cbar_kws={"label": "share of true word (row-normalised)"},
        linewidths=0.5, linecolor="white",
    )
    ax.set_xlabel("Predicted next word")
    ax.set_ylabel("True next word")
    ax.set_title(title, color=TEXT, loc="left")
    plt.tight_layout()
    _save(fig, path)


def plot_context_seed(agg: pd.DataFrame, path):
    """Top-3 accuracy, context 5 vs 20, one panel per test set.

    Dot plot (differences are a few points, so the axis does not start at zero); the error bar is
    the standard deviation over seeds. Exact values are in results/experiments/summary.md.
    """
    tests = [t for t in config.STYLES if t in set(agg.tested_on)]
    kinds = [k for k in config.MODEL_TYPES if k in set(agg.model_type)]
    contexts = sorted(set(agg.context))
    colors, markers = [GENERAL_COLOR, PERSONAL_COLOR, "#00b894"], ["o", "s", "D"]
    fig, axes = plt.subplots(1, len(tests), figsize=(4.2 * len(tests), 4.0), squeeze=False)
    offset, x = 0.36 / max(len(contexts) - 1, 1), np.arange(len(kinds))
    for ax, test in zip(axes[0], tests, strict=False):
        for i, ctx in enumerate(contexts):
            sub = agg[(agg.tested_on == test) & (agg.context == ctx)].set_index("model_type")
            means = [sub.top3_mean.get(k, np.nan) for k in kinds]
            stds = [sub.top3_std.get(k, 0.0) for k in kinds]
            ax.errorbar(x + (i - (len(contexts) - 1) / 2) * offset, means, yerr=stds, fmt=markers[i], markersize=8,
                        color=colors[i], ecolor=colors[i], elinewidth=2, capsize=4, label=f"context = {ctx} words",
                        markeredgecolor="white", markeredgewidth=1.5)
        ax.set_xticks(x, [MODEL_LABELS[k] for k in kinds], rotation=30)
        ax.set_xlim(-0.6, len(kinds) - 0.4)
        title = "Brown (general models)" if test == "general" else f"{test.capitalize()} (personalised)"
        ax.set_title(title, color=TEXT, loc="left")
        _style_axes(ax)
    axes[0][0].set_ylabel("Top-3 accuracy (mean ± std over seeds)")
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, labelcolor=TEXT_2, loc="upper center", ncol=len(contexts))
    plt.tight_layout(rect=(0, 0, 1, 0.9))
    _save(fig, path)


def plot_hmm_transitions(hmm, path, top_n: int = 15):
    """Transition probabilities between the most frequent hidden states (POS tags)."""
    order = [i for i in np.argsort(hmm.prior)[::-1] if hmm.tags[i] != "<EOS>"][:top_n]
    cols = [*order, hmm.eos_state]
    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(
        hmm.A[np.ix_(order, cols)], ax=ax, cmap="Blues", vmin=0, annot=True, fmt=".2f", annot_kws={"size": 7},
        xticklabels=[hmm.tags[i] for i in cols], yticklabels=[hmm.tags[i] for i in order],
        cbar_kws={"label": "P(next tag | tag)"}, linewidths=0.5, linecolor="white",
    )
    ax.set_xlabel("Next tag")
    ax.set_ylabel("Current tag")
    ax.set_title(f"HMM transition matrix - {top_n} most frequent Brown tags", color=TEXT, loc="left")
    plt.tight_layout()
    _save(fig, path)

"""Evaluate every trained model on the held-out TEST sets and produce the report figures.

Outputs:
    results/metrics/metrics.csv, metrics.md    accuracy, top-3 accuracy, perplexity, macro P/R/F1, size, train time
    results/metrics/examples.md                sample completions for every model family and style
    results/figures/*.png                      model comparison, personalisation gain, training curves, HMM transitions
    results/confusion/*                        confusion matrices + per-word classification reports

Usage:  python -m predictive_text.evaluate
"""
import json

from predictive_text import config

import numpy as np
import pandas as pd
from sklearn.metrics import classification_report

from predictive_text.data.corpora import load_all_splits
from predictive_text.data.preprocessing import Vocabulary, make_sequences
from predictive_text.evaluation import plots
from predictive_text.evaluation.metrics import evaluate_model, frequency_baseline, macro_prf, top_classes
from predictive_text.inference.predictor import Predictor
from predictive_text.models import MODEL_LABELS, is_trained, load_model

EXAMPLE_PROMPTS = [
    "i do not think that",
    "she was very",
    "what is the",
    "the man in the",
    "my lord i",
    "it was a",
]


def count_params(model) -> int:
    if hasattr(model, "count_params"):
        return int(model.count_params())
    return int(model.pi.size + model.A.size + model.B.size)  # HMM


def main():
    for d in (config.METRICS_DIR, config.FIGURES_DIR, config.CONFUSION_DIR):
        d.mkdir(parents=True, exist_ok=True)
    vocab = Vocabulary.load(config.MODELS_DIR / "vocab.json")
    hist_file = config.METRICS_DIR / "histories.json"
    histories = json.loads(hist_file.read_text()) if hist_file.exists() else {}

    print("Rebuilding the same train/test splits ...", flush=True)
    datasets = load_all_splits()
    arrays = {
        name: {s: make_sequences(ds[s], vocab, config.SEQ_LEN) for s in ("train", "test")}
        for name, ds in datasets.items()
    }
    test_sets = list(config.STYLES)
    kinds = [k for k in config.MODEL_TYPES if is_trained(k, "general")]

    rows = []
    y_gen_train = arrays["general"]["train"][1]
    for test in test_sets:
        r = frequency_baseline(y_gen_train, arrays[test]["test"][1])
        rows.append({"model_type": "baseline", "trained_on": "general", "tested_on": test, **r})

    k = config.TOP_K
    for kind in kinds:
        for style in config.STYLES:
            if not is_trained(kind, style):
                continue
            model = load_model(kind, style)
            extra = {"params": count_params(model), "train_seconds": histories.get(f"{kind}_{style}", {}).get("seconds")}
            # the general model is tested everywhere; a personalised model only on its own author
            for test in test_sets if style == "general" else [style]:
                X, y = arrays[test]["test"]
                r = evaluate_model(model, X, y)
                labels = top_classes(y, config.CONFUSION_TOP_N)
                y_pred = r.pop("y_pred")
                rows.append({"model_type": kind, "trained_on": style, "tested_on": test, **r,
                             **macro_prf(y, y_pred, labels), **extra})
                print(f"{kind:11s} trained_on={style:12s} tested_on={test:12s} acc={r['accuracy']:.3f} "
                      f"top{k}={r[f'top{k}_accuracy']:.3f} ppl={r['perplexity']:.1f}", flush=True)

                if style == test:  # confusion matrix + per-word report for matching model/test pairs
                    tag = f"{kind}_{style}"
                    plots.plot_confusion(
                        y, y_pred, labels, vocab,
                        f"{MODEL_LABELS[kind]} ({style}) - {config.CONFUSION_TOP_N} most frequent words, {test} test set",
                        config.CONFUSION_DIR / f"confusion_{tag}.png",
                    )
                    report = classification_report(y, y_pred, labels=labels, target_names=vocab.decode(labels),
                                                   zero_division=0, digits=3)
                    (config.CONFUSION_DIR / f"classification_report_{tag}.txt").write_text(report)
            if kind == "hmm" and style == "general":
                plots.plot_hmm_transitions(model, config.FIGURES_DIR / "hmm_transitions.png")

    df = pd.DataFrame(rows)
    df.to_csv(config.METRICS_DIR / "metrics.csv", index=False)
    (config.METRICS_DIR / "metrics.md").write_text(df.to_markdown(index=False, floatfmt=".3f"))
    print("\n", df.to_string(index=False, float_format=lambda v: f"{v:.3f}"))

    fig = config.FIGURES_DIR
    plots.plot_model_comparison(df, "accuracy", "Top-1 accuracy (test set)", fig / "comparison_accuracy.png", "%.3f")
    plots.plot_model_comparison(df, f"top{k}_accuracy", f"Top-{k} accuracy (test set)", fig / f"comparison_top{k}_accuracy.png", "%.3f")
    plots.plot_model_comparison(df, "perplexity", "Perplexity (test set, log scale, lower is better)",
                                fig / "comparison_perplexity.png", "%.0f", log=True)
    plots.plot_personalisation(df, f"top{k}_accuracy", f"Top-{k} accuracy (test set)", fig / f"personalisation_top{k}_accuracy.png", "%.3f")
    plots.plot_personalisation(df, "perplexity", "Perplexity (log scale, lower is better)",
                               fig / "personalisation_perplexity.png", "%.0f", log=True)
    plots.plot_training_curves(histories, fig / "training_curves.png")

    # Qualitative examples: same prompt, every family and style
    lines = ["# Example completions (greedy decoding)\n"]
    for kind in kinds:
        predictors = {s: Predictor(load_model(kind, s), vocab) for s in config.STYLES if is_trained(kind, s)}
        lines.append(f"\n## {MODEL_LABELS[kind]}\n")
        lines.append("| Prompt | " + " | ".join(predictors) + " |")
        lines.append("|---" * (len(predictors) + 1) + "|")
        for prompt in EXAMPLE_PROMPTS:
            cells = [f"... {p.complete(prompt + ' ')}" for p in predictors.values()]
            lines.append(f"| *{prompt}* | " + " | ".join(cells) + " |")
    (config.METRICS_DIR / "examples.md").write_text("\n".join(lines), encoding="utf-8")
    print("\nResults written to", config.RESULTS_DIR.name + "/")


if __name__ == "__main__":
    main()

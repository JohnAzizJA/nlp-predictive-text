"""Robustness experiments: context length x random seed.

Questions:
  1. Does a longer context (20 instead of 5 previous words) help, and which family gains most?
  2. Are the differences between RNN, LSTM and GRU real, or within seed-to-seed noise?

For every (context, seed, family) the general model is trained on Brown and fine-tuned on each
author, exactly like the main pipeline, then evaluated on the same held-out test sets. The data
split is fixed (seed 42); the seed only changes weight initialisation and batch shuffling.
Models are not kept (metrics only). The HMM has no random seed and is only re-evaluated with
longer windows. Seed 42 at context 5 is the main run (models/), so it is evaluated, not retrained.

Usage:
    python -m predictive_text.experiments                 # run the full grid (resumable)
    python -m predictive_text.experiments --summarise     # tables + figure from the finished runs
"""
import argparse
import time

import keras
import numpy as np
import pandas as pd

from predictive_text import config
from predictive_text.data.corpora import load_all_splits
from predictive_text.data.preprocessing import Vocabulary, make_sequences
from predictive_text.evaluation.metrics import evaluate_model
from predictive_text.models import MODEL_LABELS, load_model
from predictive_text.models.neural import build_neural_model, compile_model
from predictive_text.train import _fit

CONTEXTS = [5, 20]
SEEDS = [42, 1, 2]
OUT_DIR = config.RESULTS_DIR / "experiments"
RUNS_FILE = OUT_DIR / "runs.csv"


def _evaluate(model, arrays, tests, row: dict) -> list[dict]:
    rows = []
    for test in tests:
        X, y = arrays[test]["test"]
        r = evaluate_model(model, X, y)
        r.pop("y_pred")
        rows.append({**row, "tested_on": test, **r})
    return rows


def run_one(kind, context, seed, arrays, vocab) -> list[dict]:
    """Train (or, for the main run / HMM, load) general + personalised models and evaluate them."""
    base = {"model_type": kind, "context": context, "seed": seed}
    reuse = kind == "hmm" or (context == config.SEQ_LEN and seed == config.SEED)
    rows = []
    keras.utils.set_random_seed(seed)

    if reuse:
        general = load_model(kind, "general")
    else:
        general = build_neural_model(kind, len(vocab), seq_len=context)
        _fit(general, arrays["general"], config.GENERAL_EPOCHS, f"{kind.upper()} general ctx={context} seed={seed}")
    rows += _evaluate(general, arrays, config.STYLES, {**base, "trained_on": "general"})

    for author in config.AUTHORS:
        if reuse:
            personal = load_model(kind, author)
        else:
            personal = keras.models.clone_model(general)
            personal.set_weights(general.get_weights())
            compile_model(personal, config.FINETUNE_LR)
            _fit(personal, arrays[author], config.FINETUNE_EPOCHS, f"{kind.upper()} -> {author} ctx={context} seed={seed}")
        rows += _evaluate(personal, arrays, [author], {**base, "trained_on": author})
    return rows


def run_grid(kinds) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    done = pd.read_csv(RUNS_FILE) if RUNS_FILE.exists() else pd.DataFrame(columns=["model_type", "context", "seed"])
    finished = set(zip(done.model_type, done.context, done.seed, strict=False))
    vocab = Vocabulary.load(config.MODELS_DIR / "vocab.json")
    datasets = load_all_splits()

    for context in CONTEXTS:
        arrays = {name: {s: make_sequences(v, vocab, context) for s, v in ds.items()} for name, ds in datasets.items()}
        for kind in kinds:
            for seed in [config.SEED] if kind == "hmm" else SEEDS:
                if (kind, context, seed) in finished:
                    continue
                start = time.time()
                rows = run_one(kind, context, seed, arrays, vocab)
                for r in rows:
                    r["seconds"] = time.time() - start
                pd.DataFrame(rows).to_csv(RUNS_FILE, mode="a", header=not RUNS_FILE.exists(), index=False)
                print(f">>> finished {kind} context={context} seed={seed} in {time.time() - start:.0f}s", flush=True)
                keras.backend.clear_session()


# ------------------------------------------------------------------ summary
def summarise_runs(runs: pd.DataFrame) -> pd.DataFrame:
    """Mean and standard deviation over seeds, for the relevant (model, test set) pairs:
    general models on Brown and personalised models on their own author."""
    rel = runs[(runs.trained_on == runs.tested_on)]
    agg = rel.groupby(["model_type", "context", "tested_on"]).agg(
        seeds=("seed", "nunique"),
        top1_mean=("accuracy", "mean"), top1_std=("accuracy", "std"),
        top3_mean=(f"top{config.TOP_K}_accuracy", "mean"), top3_std=(f"top{config.TOP_K}_accuracy", "std"),
        ppl_mean=("perplexity", "mean"), ppl_std=("perplexity", "std"),
    ).reset_index()
    order = {k: i for i, k in enumerate(config.MODEL_TYPES)}
    tests = {t: i for i, t in enumerate(config.STYLES)}
    agg = agg.sort_values(by=["tested_on", "context", "model_type"],
                          key=lambda s: s.map(tests) if s.name == "tested_on" else s.map(order) if s.name == "model_type" else s)
    return agg.fillna({"top1_std": 0.0, "top3_std": 0.0, "ppl_std": 0.0})


def _fmt(mean, std, digits=3):
    return f"{mean:.{digits}f} ± {std:.{digits}f}"


def write_summary(runs: pd.DataFrame) -> None:
    from predictive_text.evaluation import plots

    agg = summarise_runs(runs)
    agg.to_csv(OUT_DIR / "summary.csv", index=False)
    lines = ["# Context length x seed experiments\n",
             "Mean ± standard deviation over seeds (HMM: deterministic, one run). "
             "General models on Brown, personalised models on their own author.\n"]
    for test in config.STYLES:
        sub = agg[agg.tested_on == test]
        lines.append(f"\n## {test.capitalize()} test set\n")
        lines.append("| Model | Context | Seeds | Top-1 | Top-3 | Perplexity |")
        lines.append("|---|---:|---:|---|---|---|")
        for _, r in sub.iterrows():
            lines.append(f"| {MODEL_LABELS[r.model_type]} | {r.context} | {r.seeds} | {_fmt(r.top1_mean, r.top1_std)} | "
                         f"{_fmt(r.top3_mean, r.top3_std)} | {_fmt(r.ppl_mean, r.ppl_std, 1)} |")
    (OUT_DIR / "summary.md").write_text("\n".join(lines), encoding="utf-8")
    plots.plot_context_seed(agg, config.FIGURES_DIR / "context_seed_top3_accuracy.png")
    print("\n".join(lines))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--models", nargs="+", default=config.MODEL_TYPES, choices=config.MODEL_TYPES)
    parser.add_argument("--summarise", action="store_true", help="only build the summary from finished runs")
    args = parser.parse_args()
    np.set_printoptions(precision=3)
    if not args.summarise:
        run_grid(args.models)
    write_summary(pd.read_csv(RUNS_FILE))


if __name__ == "__main__":
    main()

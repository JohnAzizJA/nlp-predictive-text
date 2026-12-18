import pandas as pd
import pytest

from predictive_text.experiments import summarise_runs


def _row(kind, ctx, seed, trained_on, tested_on, top3):
    return dict(model_type=kind, context=ctx, seed=seed, trained_on=trained_on, tested_on=tested_on,
                n=10, accuracy=top3 / 2, top3_accuracy=top3, perplexity=100.0)


def test_summary_averages_over_seeds_and_keeps_only_matching_pairs():
    runs = pd.DataFrame([
        _row("gru", 5, 1, "general", "general", 0.30),
        _row("gru", 5, 2, "general", "general", 0.32),
        _row("gru", 5, 1, "general", "austen", 0.10),   # general model on an author: not summarised
        _row("gru", 5, 1, "austen", "austen", 0.40),
        _row("hmm", 5, 42, "general", "general", 0.20),
    ])
    agg = summarise_runs(runs).set_index(["model_type", "tested_on"])
    assert agg.loc[("gru", "general"), "seeds"] == 2
    assert agg.loc[("gru", "general"), "top3_mean"] == pytest.approx(0.31)
    assert agg.loc[("gru", "general"), "top3_std"] == pytest.approx(0.01414, abs=1e-4)
    assert agg.loc[("gru", "austen"), "top3_mean"] == pytest.approx(0.40)
    assert agg.loc[("hmm", "general"), "top3_std"] == 0.0  # single run -> 0, not NaN

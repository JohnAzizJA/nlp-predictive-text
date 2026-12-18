"""Streamlit demo:  streamlit run app.py"""
import re

import pandas as pd
import streamlit as st

from predictive_text import config
from predictive_text.data.preprocessing import Vocabulary, tokenize
from predictive_text.inference.predictor import Predictor
from predictive_text.models import MODEL_LABELS, is_trained, load_model

st.set_page_config(page_title="Predictive Text", page_icon="⌨️", layout="wide")

STYLE_LABELS = {"general": "General English (Brown)", **{a: f"{a.capitalize()} style" for a in config.AUTHORS}}
MODEL_DESCRIPTIONS = {
    "hmm": "Hidden Markov Model - hidden states are POS tags; forward algorithm over the context.",
    "rnn": "Simple (Elman) RNN - one tanh recurrent layer.",
    "lstm": "LSTM - gated memory cell, resists vanishing gradients.",
    "gru": "GRU - lighter gated recurrent unit (update + reset gates).",
    "transformer": "Transformer - 2 causal self-attention blocks, 4 heads, position embeddings.",
}


@st.cache_resource(show_spinner="Loading model ...")
def get_predictor(kind: str, style: str) -> Predictor:
    return Predictor.load(kind, style)


@st.cache_resource
def get_vocab() -> Vocabulary:
    return Vocabulary.load(config.MODELS_DIR / "vocab.json")


if "text" not in st.session_state:
    st.session_state.text = ""


def append_word(word: str):
    """Accept a suggestion: replace the partial word being typed (if any) and add a space."""
    text = st.session_state.text
    if text and re.search(r"[A-Za-z']$", text):  # mid-word: drop the partial word
        text = re.sub(r"[A-Za-z']+$", "", text)
    elif text and not text[-1].isspace():          # after punctuation: just add a space
        text += " "
    st.session_state.text = f"{text}{word} "


def append_completion(completion: str):
    st.session_state.text = st.session_state.text + completion


# ------------------------------------------------------------------- sidebar
trained_kinds = [k for k in config.MODEL_TYPES if is_trained(k, "general")]
if not trained_kinds:
    st.error("No trained models found. Run `python -m predictive_text.train` first.")
    st.stop()

with st.sidebar:
    st.header("Settings")
    kind = st.radio("Model family", trained_kinds, format_func=MODEL_LABELS.get,
                    index=trained_kinds.index("gru") if "gru" in trained_kinds else 0)
    st.caption(MODEL_DESCRIPTIONS[kind])
    style = st.selectbox("Writing style (user profile)", config.STYLES, format_func=STYLE_LABELS.get)
    k = st.slider("Number of suggestions", 1, 5, config.TOP_K)
    # Fixed default + key: a default that depends on `style` would reset the user's choice.
    compare = st.radio("Compare with", ["nothing", "the general model", "all model families"], index=1,
                       key="compare", help="'the general model' has no effect when the style is already general.")
    st.caption("Personalised models = the general model adapted to one author's text "
               "(fine-tuning for neural models, Baum-Welch for the HMM).")

tab_demo, tab_results = st.tabs(["Autocomplete demo", "Evaluation results"])

# ---------------------------------------------------------------------- demo
with tab_demo:
    st.title("Predictive Text - sentence autocomplete")
    st.text_area("Start typing (end with a space for next-word suggestions, or stop mid-word to complete it):",
                 key="text", height=110)
    text = st.session_state.text

    if compare == "all model families":
        panels = [(kk, style) for kk in trained_kinds]
    elif compare == "the general model" and style != "general":
        panels = [(kind, style), (kind, "general")]
    else:
        panels = [(kind, style)]

    per_row = 3 if len(panels) > 2 else len(panels)
    for start in range(0, len(panels), per_row):
        for col, (kk, s) in zip(st.columns(per_row), panels[start : start + per_row], strict=False):
            with col:
                st.subheader(f"{MODEL_LABELS[kk]} · {STYLE_LABELS[s]}")
                if not is_trained(kk, s):
                    st.warning(f"Model {kk}_{s} not trained yet.")
                    continue
                predictor = get_predictor(kk, s)
                suggestions = predictor.suggest(text, k=k)
                btn_cols = st.columns(max(len(suggestions), 1))
                for i, (word, prob) in enumerate(suggestions):
                    btn_cols[i].button(f"{word}  ·  {prob:.0%}", key=f"{kk}_{s}_{i}", on_click=append_word,
                                       args=(word,), width="stretch")
                completion = predictor.complete(text)
                st.markdown(f"**Sentence completion:** {text}**_{completion}_**")
                st.button("Accept completion", key=f"accept_{kk}_{s}", on_click=append_completion, args=(completion,))

    if kind == "hmm" and tokenize(text):
        with st.expander("HMM hidden states (Viterbi POS tags of your text)"):
            tokens = tokenize(text)
            tags = load_model("hmm", style).most_likely_tags(tokens, get_vocab())
            st.dataframe(pd.DataFrame([tags], columns=tokens), hide_index=True)

# ------------------------------------------------------------------- results
with tab_results:
    metrics_file = config.METRICS_DIR / "metrics.csv"
    if not metrics_file.exists():
        st.info("Run `python -m predictive_text.evaluate` to generate the evaluation results.")
    else:
        df = pd.read_csv(metrics_file)
        st.subheader("Test-set metrics")
        st.dataframe(df, width="stretch", hide_index=True)
        fig = config.FIGURES_DIR
        for name, caption in [
            ("comparison_top3_accuracy.png", "Top-3 accuracy: all model families"),
            ("comparison_accuracy.png", "Top-1 accuracy: all model families"),
            ("comparison_perplexity.png", "Perplexity (lower is better)"),
            ("personalisation_top3_accuracy.png", "Personalisation gain: general vs personalised"),
            ("personalisation_perplexity.png", "Personalisation gain: perplexity"),
            ("training_curves.png", "Training curves of the neural models"),
            ("hmm_transitions.png", "HMM transition matrix"),
        ]:
            if (fig / name).exists():
                st.image(str(fig / name), caption=caption)
        cms = sorted(p.stem.replace("confusion_", "") for p in config.CONFUSION_DIR.glob("confusion_*.png"))
        if cms:
            choice = st.selectbox("Confusion matrix", cms)
            st.image(str(config.CONFUSION_DIR / f"confusion_{choice}.png"))

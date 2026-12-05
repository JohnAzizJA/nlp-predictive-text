"""Streamlit demo:  streamlit run app.py"""
import re

from src import config

import pandas as pd
import streamlit as st

from src.model import model_path
from src.predict import Predictor

st.set_page_config(page_title="Predictive Text", page_icon="⌨️", layout="wide")

STYLES = ["general"] + list(config.AUTHORS)
STYLE_LABELS = {"general": "General English (Brown)", **{a: f"{a.capitalize()} style" for a in config.AUTHORS}}


@st.cache_resource(show_spinner="Loading model ...")
def get_predictor(kind: str, style: str) -> Predictor:
    return Predictor.load(kind, style)


def available(kind: str, style: str) -> bool:
    return model_path(kind, style).exists()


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
with st.sidebar:
    st.header("Settings")
    kind = st.radio("Model", [k.upper() for k in config.MODEL_TYPES], horizontal=True).lower()
    label = st.selectbox("Writing style (user profile)", [STYLE_LABELS[s] for s in STYLES])
    style = {v: k for k, v in STYLE_LABELS.items()}[label]
    k = st.slider("Number of suggestions", 1, 5, config.TOP_K)
    compare = st.checkbox("Compare with the general model", value=style != "general")
    st.caption("Personalised models = the general model fine-tuned on one author's text.")

if not available(kind, "general"):
    st.error("No trained models found. Run `python -m src.train` first.")
    st.stop()

tab_demo, tab_results = st.tabs(["Autocomplete demo", "Evaluation results"])

# ---------------------------------------------------------------------- demo
with tab_demo:
    st.title("Predictive Text - sentence autocomplete")
    st.text_area("Start typing (end with a space for next-word suggestions, or stop mid-word to complete it):",
                 key="text", height=110)
    text = st.session_state.text

    columns = [style] + (["general"] if compare and style != "general" else [])
    for col, s in zip(st.columns(len(columns)), columns):
        with col:
            st.subheader(STYLE_LABELS[s])
            if not available(kind, s):
                st.warning(f"Model {kind}_{s} not trained yet.")
                continue
            predictor = get_predictor(kind, s)
            suggestions = predictor.suggest(text, k=k)
            btn_cols = st.columns(max(len(suggestions), 1))
            for i, (word, prob) in enumerate(suggestions):
                btn_cols[i].button(f"{word}  ·  {prob:.0%}", key=f"{s}_{i}", on_click=append_word, args=(word,),
                                   use_container_width=True)
            completion = predictor.complete(text)
            st.markdown(f"**Sentence completion:** {text}**_{completion}_**")
            st.button("Accept completion", key=f"accept_{s}", on_click=append_completion, args=(completion,))

# ------------------------------------------------------------------- results
with tab_results:
    res = config.RESULTS_DIR
    if not (res / "metrics.csv").exists():
        st.info("Run `python -m src.evaluate` to generate the evaluation results.")
    else:
        df = pd.read_csv(res / "metrics.csv")
        st.subheader("Test-set metrics")
        st.dataframe(df, use_container_width=True, hide_index=True)
        for name, caption in [
            ("top3_accuracy_comparison.png", "Top-3 accuracy: general vs personalised"),
            ("accuracy_comparison.png", "Top-1 accuracy: general vs personalised"),
            ("perplexity_comparison.png", "Perplexity (lower is better)"),
            ("training_curves.png", "Training curves"),
        ]:
            if (res / name).exists():
                st.image(str(res / name), caption=caption)
        cms = sorted(p.stem.replace("confusion_", "") for p in res.glob("confusion_*.png"))
        if cms:
            choice = st.selectbox("Confusion matrix", cms)
            st.image(str(res / f"confusion_{choice}.png"))

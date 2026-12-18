"""Central configuration: paths, dataset choices and hyper-parameters."""
import os
from pathlib import Path

# Keras 3 runs on several backends. We default to PyTorch so the project works
# without TensorFlow installed; an explicit KERAS_BACKEND env var still wins.
os.environ.setdefault("KERAS_BACKEND", "torch")

ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT / "models"            # trained weights (generated, not in git)
RESULTS_DIR = ROOT / "results"
METRICS_DIR = RESULTS_DIR / "metrics"   # csv / markdown tables, logs, training histories
FIGURES_DIR = RESULTS_DIR / "figures"   # comparison charts, training curves
CONFUSION_DIR = RESULTS_DIR / "confusion"  # confusion matrices + per-word classification reports

SEED = 42

# ---- Data -------------------------------------------------------------------
# "General English" corpus used to pre-train every language model. Brown is
# POS-tagged, which also gives the HMM its hidden states.
GENERAL_CORPUS = "brown"

# Each author plays the role of one "user" with a personal writing style.
AUTHORS = {
    "austen": ["austen-emma.txt", "austen-persuasion.txt", "austen-sense.txt"],
    "chesterton": ["chesterton-ball.txt", "chesterton-brown.txt", "chesterton-thursday.txt"],
    "shakespeare": ["shakespeare-caesar.txt", "shakespeare-hamlet.txt", "shakespeare-macbeth.txt"],
}
STYLES = ["general", *AUTHORS]

TEST_SIZE = 0.20  # 80 % train / 20 % test (split by sentence)
VAL_SIZE = 0.10   # 10 % of the training part is held out for validation

# ---- Pre-processing ---------------------------------------------------------
VOCAB_SIZE = 10_000  # most frequent words kept (incl. special tokens)
MIN_FREQ = 2
SEQ_LEN = 20         # number of previous words every model sees (20 beat 5, see report 6.5)

# ---- Models -----------------------------------------------------------------
NEURAL_TYPES = ["rnn", "lstm", "gru", "transformer"]
MODEL_TYPES = ["hmm", *NEURAL_TYPES]

# Recurrent models (RNN / LSTM / GRU)
EMBED_DIM = 100
HIDDEN_UNITS = 128
DROPOUT = 0.2

# Transformer (small encoder over the context window, predicts from the last position)
TF_DIM = 128
TF_HEADS = 4
TF_FF_DIM = 256
TF_LAYERS = 2
TF_DROPOUT = 0.1

# HMM (hidden states = Brown POS tags; personalised with MAP Baum-Welch)
HMM_MIN_TAG_COUNT = 100       # rarer Brown tags are merged into one "X" state
HMM_TRANSITION_SMOOTHING = 0.1
HMM_EMISSION_SMOOTHING = 0.01
HMM_EM_ITERATIONS = 3         # Baum-Welch iterations when adapting to an author
HMM_PRIOR_WEIGHT = 2_000.0    # strength of the general-model prior during adaptation

# ---- Training ---------------------------------------------------------------
BATCH_SIZE = 512
GENERAL_EPOCHS = 10
GENERAL_LR = 1e-3
FINETUNE_EPOCHS = 6
FINETUNE_LR = 3e-4
PATIENCE = 2

# ---- Evaluation -------------------------------------------------------------
TOP_K = 3
CONFUSION_TOP_N = 15  # confusion matrix over the N most frequent test words

"""Central configuration: paths, dataset choices and hyper-parameters."""
import os
from pathlib import Path

# Keras 3 runs on several backends. We default to PyTorch so the project works
# without TensorFlow installed; an explicit KERAS_BACKEND env var still wins.
os.environ.setdefault("KERAS_BACKEND", "torch")

ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT / "models"
RESULTS_DIR = ROOT / "results"

SEED = 42

# ---- Data -------------------------------------------------------------------
# "General English" corpus used to pre-train the language model.
GENERAL_CORPUS = "brown"

# Each author plays the role of one "user" with a personal writing style.
AUTHORS = {
    "austen": ["austen-emma.txt", "austen-persuasion.txt", "austen-sense.txt"],
    "chesterton": ["chesterton-ball.txt", "chesterton-brown.txt", "chesterton-thursday.txt"],
    "shakespeare": ["shakespeare-caesar.txt", "shakespeare-hamlet.txt", "shakespeare-macbeth.txt"],
}

TEST_SIZE = 0.20  # 80 % train / 20 % test (split by sentence)
VAL_SIZE = 0.10   # 10 % of the training part is held out for validation

# ---- Pre-processing ---------------------------------------------------------
VOCAB_SIZE = 10_000  # most frequent words kept (incl. special tokens)
MIN_FREQ = 2
SEQ_LEN = 5          # number of previous words the model sees

# ---- Model ------------------------------------------------------------------
EMBED_DIM = 100
HIDDEN_UNITS = 128
DROPOUT = 0.2
MODEL_TYPES = ["lstm", "gru"]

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

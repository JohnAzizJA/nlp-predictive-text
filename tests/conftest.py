import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from predictive_text import config  # noqa: E402,F401  (sets the Keras backend before keras is imported)

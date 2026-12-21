"""Paths and constants of the deliverable.

All paths are relative to the deliverable root (folder of the notebook and of predict.py): the same folder works
in Jupyter and on Google Colab. No file is created at import time."""
import os
from pathlib import Path


def find_root() -> Path:
    """Deliverable root: HICK_ROOT if set, else the parent of src/ (predict.py), else the current folder.

    Returns an absolute path. In the notebook `__file__` does not exist: the environment cell sets HICK_ROOT."""
    if os.environ.get("HICK_ROOT"):
        return Path(os.environ["HICK_ROOT"]).resolve()
    try:
        return Path(__file__).resolve().parents[1]
    except NameError:
        return Path.cwd().resolve()


ROOT = find_root()
WORK = ROOT / "work"
ARTIFACTS = WORK / "artifacts"                      # frozen constants (readable JSON), fitted on the train set
STUDENT_DIR = WORK / "models" / "student_tfidf_v2"  # delivered final student (model of the final submission)
STUDENT_FILE = "model.joblib"
PSEUDO_NOTE_TRAIN = WORK / "pseudo_note" / "C_clean__train.parquet"
RETRAIN_DIR = WORK / "retraining"
EXTERNAL = WORK / "external"                        # human lexicons and EmoBank (NOT provided, training only)
OUTPUT_DIR = ROOT / "outputs"                       # predictions (never next to the notebook)
FEATURES_DICTIONARY = ROOT / "Features_dictionary_EN_FR.xlsx"

# Columns of the input format (x_train_final / x_test_final) and of the output format (y_test_zero).
ID_COL, TEXT_COL, DATE_COL, SOURCE_COL = "id", "clean_text", "date", "source"
META_COLS = [ID_COL, TEXT_COL, DATE_COL, SOURCE_COL]
TARGETS = ["valence_chunks_weighted_mean", "arousal_chunks_weighted_mean"]
FR_SOURCES = ("assemblee", "senat")
SOURCES = ["assemblee", "senat", "uk_commons", "us_congress"]
T0_COLS = {"V": "nrc_V_mean", "A": "nrc_A_mean"}    # teacher T0: NRC columns provided by the dataset
SEED = 20261128

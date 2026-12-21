"""Code check: preprocessing + prediction of both targets on a CSV, without training.

Usage: python predict.py --input example_10000_rows.csv --output outputs/predictions.csv [--nrows 10000]

Input: any CSV in the x_test_final format (id, clean_text, date, source + provided variables).
Missing, extra or reordered columns are accepted: the schema is repaired (src/schema.py) and each repair is
reported; a language other than French / English → unknown-language mode (src/language.py).
Output: id, valence_chunks_weighted_mean, arousal_chunks_weighted_mean (values in [0,1], none missing).
Models: TF-IDF + Ridge student trained from scratch and frozen constants in work/; no lexicon, no network access.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from src.config import STUDENT_DIR  # noqa: E402
from src.pipeline import Predictor  # noqa: E402


def main() -> None:
    """Reads the command-line arguments and runs the prediction."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", required=True, help="input CSV")
    ap.add_argument("--output", required=True, help="output CSV")
    ap.add_argument("--model", default=str(STUDENT_DIR), help="student folder (default: the delivered student)")
    ap.add_argument("--nrows", type=int, default=None, help="predict only the first N rows of the input (default: all)")
    args = ap.parse_args()
    Predictor(Path(args.model)).run(Path(args.input), Path(args.output), nrows=args.nrows)


if __name__ == "__main__":
    main()

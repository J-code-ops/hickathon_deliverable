"""Full prediction chain: raw CSV → check → student → calibrated blend → output CSV.

Role: the only prediction function, used by `predict.py` and by the notebook (which calls its steps one by one
to show them). No network access, no lexicon, no pre-trained model: the student and the frozen constants of
work/ contain everything needed.
"""
import time
from pathlib import Path

import numpy as np
import pandas as pd

from .calibration import CCCCalibration
from .config import ARTIFACTS, STUDENT_DIR, STUDENT_FILE, TARGETS
from .final_blend import FinalBlend
from .schema import SchemaChecker
from .student import TfidfStudent


class Predictor:
    """Predicts both targets of a file in the x_test_final format (missing or extra columns accepted).

    Steps (methods): read → preprocess → predict_student → blend → write; run() chains them.
    """

    def __init__(self, student_dir: Path = STUDENT_DIR, artifacts: Path = ARTIFACTS, log=print):
        """Parameters: student_dir (student folder), artifacts (frozen constants), log (display)."""
        self.log = log
        self.student = TfidfStudent.load(Path(student_dir) / STUDENT_FILE)
        self.blender = FinalBlend(CCCCalibration.load(Path(artifacts) / "calibration.json"), artifacts)
        self.info: dict = {}

    def read(self, input_csv: Path, nrows: int | None = None) -> pd.DataFrame:
        """Reads the input CSV as is (only its first `nrows` rows if given) and records its columns."""
        df = pd.read_csv(input_csv, nrows=nrows)
        self.info = {"input": str(input_csv), "rows": len(df), "input_columns": list(df.columns)}
        return df

    def preprocess(self, df: pd.DataFrame) -> pd.DataFrame:
        """Checks and repairs the schema (SchemaChecker); warnings go to info["schema_warnings"]."""
        df, warnings = SchemaChecker.check(df, self.log)
        self.info["schema_warnings"] = warnings
        return df

    def predict_student(self, df: pd.DataFrame) -> pd.DataFrame:
        """Raw student prediction (id, V, A); text-only rows counted in info."""
        pred, inf = self.student.predict_df(df, log=self.log)
        self.info.update(missing_columns=inf["missing_columns"], text_only_rows=inf["text_only_rows"])
        return pred

    def blend(self, df: pd.DataFrame, student_pred: pd.DataFrame) -> pd.DataFrame:
        """Calibrated blend (or fallback), then clipping to [0,1]; returns the table in the submission format."""
        pred, fin = self.blender.apply(df, student_pred, self.log)
        self.info.update(fin)
        tab_cols = [] if self.info.get("missing_columns") else list(self.student.tab.columns)
        used = {"id"}
        for d, names in fin["components_used"].items():
            for n in names:
                used.update(FinalBlend.component_columns(n, d, tab_cols))
        cols = self.info["input_columns"]
        self.info["columns_used"] = [c for c in cols if c in used or (c == "text" and "clean_text" not in cols)]
        self.info["columns_ignored"] = [c for c in cols if c not in self.info["columns_used"]]
        # clipped to the [0,1] format; a non-finite value (impossible in practice) would become 0.5
        return pd.DataFrame({"id": pred["id"].values,
                             TARGETS[0]: np.clip(np.nan_to_num(pred["V"].to_numpy(np.float64), nan=0.5), 0, 1),
                             TARGETS[1]: np.clip(np.nan_to_num(pred["A"].to_numpy(np.float64), nan=0.5), 0, 1)})

    def write(self, out: pd.DataFrame, output_csv: Path) -> None:
        """Writes the output CSV (id, valence, arousal; 7 decimals), creating its folder if needed."""
        assert out[TARGETS].notna().all().all() and list(out.columns) == ["id"] + TARGETS
        Path(output_csv).parent.mkdir(parents=True, exist_ok=True)
        out.to_csv(output_csv, index=False, float_format="%.7f")

    def run(self, input_csv: Path, output_csv: Path, nrows: int | None = None) -> dict:
        """Chains all the steps (first `nrows` rows only if given). Returns a summary (rows, time, language, modes,
        columns used / ignored)."""
        t0 = time.time()
        df = self.preprocess(self.read(input_csv, nrows))
        out = self.blend(df, self.predict_student(df))
        self.write(out, output_csv)
        self.info["seconds"] = round(time.time() - t0, 2)
        self.info["output"] = str(output_csv)
        self.log(self.summary())
        return self.info

    def summary(self) -> str:
        """Readable final message: rows, time, language, mode per target, columns used and ignored.

        Never fails: if the last prediction did not complete (e.g. the input file could not be read), says so."""
        i = self.info
        if "rows" not in i:
            return "No prediction completed with this predictor (input file not read): see the error of the prediction cell"
        ign = i.get("columns_ignored", [])
        lines = [f"Rows predicted: {i['rows']:,}" + (f" in {i['seconds']} s" if "seconds" in i else ""),
                 f"Detected language: {i.get('language')} {i.get('language_share', '')}",
                 *(f"Mode {d}: {m}" for d, m in i.get("mode", {}).items()),
                 f"Columns used ({len(i.get('columns_used', []))}): {', '.join(i.get('columns_used', []))}",
                 f"Columns ignored ({len(ign)}): " + (", ".join(ign[:15]) + (f"… (+{len(ign) - 15})" if len(ign) > 15 else "")
                                                         if ign else "none")]
        if i.get("schema_warnings"):
            lines.append("Schema repairs: " + "; ".join(i["schema_warnings"]))
        return "\n".join(lines)

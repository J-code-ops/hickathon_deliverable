"""Final blend calibrated for the CCC: 13 variables per target, frozen constants (final submission).

z = Σ_j w_j·(u_j − ū_j), then p = ȳ + τ·z/σ_z: p has the target mean ȳ and standard deviation τ. Weights
w = (Γ + εI)⁻¹κ (Γ: covariance matrix of the variables on the test set; κ_j = Cov(u_j, y), measured on the
leaderboard). No centring is recomputed on the input file. D_pc1 missing → zero contribution; another variable
missing → calibrated student alone; language other than fr / en → UnknownLanguageFallback."""
from pathlib import Path

import numpy as np
import pandas as pd

from .config import ARTIFACTS, T0_COLS
from .indicators import SittingPrior, StructuralIndicators
from .intensity import IntensityT7
from .language import LanguageDetector, UnknownLanguageFallback
from .provided_d import ProvidedD


class FinalBlend:
    """Computes the blend variables on a file and applies the frozen constants."""

    NEUTRAL_IF_MISSING = {"D_pc1"}

    def __init__(self, cal: dict, artifacts: Path = ARTIFACTS):
        """Parameters: cal, loaded calibration.json (CCCCalibration.load); artifacts, folder of the constants."""
        self.cal, self.artifacts = cal, Path(artifacts)
        self.structural = StructuralIndicators(self.artifacts / "frequent_texts.json")
        self._cache: dict = {}

    @staticmethod
    def component_columns(name: str, d: str, student_cols: list[str]) -> list[str]:
        """Columns of the input file read by the variable `name` for target d."""
        if name in ("tfidf_v2", "X_stuA"):
            return ["clean_text"] + student_cols
        return {"T0": [T0_COLS[d]], "D_pc1": ProvidedD.D_COLS, "S_fr": ["source"], "S_proc": ["clean_text"],
                "S_senat": ["source"], "S_ukus": ["source"], "S_2023": ["date"], "LOGLEN": ["clean_text"],
                "S_freq": ["clean_text"], "D_did": ["clean_text"], "SPRIOR": ["source", "date"],
                "P7": ["clean_text", "source"], "LEN": ["clean_text"]}.get(
            name, ["clean_text", "source", "date"])          # T7eq, T7_i, T7_c: text, chamber, period

    def _t7z(self, df: pd.DataFrame) -> np.ndarray:
        """z-scores of the 6 intensity components (computed once per file)."""
        if "t7z" not in self._cache:
            self._cache["t7z"] = IntensityT7.load(self.artifacts / "t7.json").z_scores(df)
        return self._cache["t7z"]

    def component(self, name: str, d: str, df: pd.DataFrame, student_pred: pd.DataFrame) -> np.ndarray | None:
        """Values of the variable `name` for target d; None if it cannot be computed on this file.

        Variables: tfidf_v2 (student, target d), X_stuA (student, arousal, used for valence), T0 (provided
        column), S_* / LOGLEN / D_did (StructuralIndicators), SPRIOR (SittingPrior), T7eq (IntensityT7, sum),
        T7_i / T7_c (components i and c of T7, clipped to ±4), D_pc1 (ProvidedD).
        """
        if name == "tfidf_v2":
            return student_pred[d].to_numpy(np.float64)
        if name == "X_stuA":
            return student_pred["A"].to_numpy(np.float64)
        if name == "T0":
            c = T0_COLS[d]
            return df[c].to_numpy(np.float64) if c in df.columns and df[c].notna().all() else None
        if name in StructuralIndicators.NAMES:
            return self.structural.compute(name, df)
        if name == "SPRIOR":
            return SittingPrior.load(self.artifacts / "sitting_prior.json").transform(df, d)
        if name == "T7eq":
            return IntensityT7.load(self.artifacts / "t7eq.json").transform(df)
        if name in ("T7_i", "T7_c"):
            return np.clip(self._t7z(df)[:, IntensityT7.COMPONENTS.index(name[-1])], -4.0, 4.0)
        if name == "D_pc1":
            return ProvidedD.load(self.artifacts / "option_D.json").transform(df)
        raise KeyError(f"unknown blend variable: {name}")

    def apply(self, df: pd.DataFrame, student_pred: pd.DataFrame, log=print) -> tuple[pd.DataFrame, dict]:
        """Final prediction (before clipping to [0,1]).

        Parameters: df, checked file (SchemaChecker); student_pred, raw student prediction (id, V, A).
        Returns (DataFrame id, V, A; info: language, mode per target, variables used per target).
        """
        self._cache = {}
        lang, share = LanguageDetector.file_language(df["clean_text"])
        info = {"language": lang, "language_share": {k: round(v, 3) for k, v in list(share.items())[:4]},
                "mode": {}, "components_used": {}}
        log(f"[language] detected for the file: {lang} ({info['language_share']})")
        out = student_pred.copy()
        if lang not in ("fr", "en", "mixed"):
            fb = UnknownLanguageFallback(self.cal, IntensityT7.load(self.artifacts / "t7.json"))
            preds, info["mode"], info["components_used"] = fb.predict(df, log)
            for d, p in preds.items():
                out[d] = p
            return out, info
        for d in "VA":
            c = self.cal["final"][d]
            comps = {n: self.component(n, d, df, student_pred) for n in c["names"]}
            missing = [n for n, v in comps.items() if v is None]
            for n, cp in zip(c["names"], c.get("caps") or [None] * len(c["names"])):
                if cp is not None and comps[n] is not None:      # variable as submitted (frozen bounds)
                    comps[n] = np.clip(comps[n], cp[0], cp[1])
            neutral = {}
            for n, mu in zip(c["names"], c["means"]):
                if n in self.NEUTRAL_IF_MISSING and comps[n] is not None and np.isnan(comps[n]).any():
                    neutral[n] = int(np.isnan(comps[n]).sum())
                    comps[n] = np.where(np.isnan(comps[n]), mu, comps[n])       # zero contribution on these rows
                    log(f"[calibration] {d}: {n} absent or incomplete on {neutral[n]} row(s) → frozen mean")
            if not missing:
                z = sum(w * (comps[n] - mu) for n, w, mu in zip(c["names"], c["weights"], c["means"]))
                out[d] = c["ybar"] + c["tau"] * z / c["sd_comb"]                 # p = ȳ + τ·z/σ_z
                info["mode"][d] = "calibrated blend" + (f" (neutralised: {neutral})" if neutral else "")
                info["components_used"][d] = [n for n in c["names"] if neutral.get(n, 0) < len(df)]
            else:
                f = c["fallback"]          # calibrated student alone: p = ȳ + τ·(u − ū)/σ_u, ū and σ_u frozen
                out[d] = c["ybar"] + f["sign"] * c["tau"] * (student_pred[d].to_numpy(np.float64) - f["mean"]) / f["sd"]
                info["mode"][d] = f"calibrated student alone (absent: {missing})"
                info["components_used"][d] = ["tfidf_v2"]
                log(f"[calibration] {d}: absent variable(s) {missing} → fallback to the calibrated student alone")
            log(f"[mode] {d}: {info['mode'][d]}")
        return out, info

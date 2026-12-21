"""Input-file check and the student's tabular variables.

SchemaChecker repairs a file with missing, extra or reordered columns and reports it; TabularFeatures
standardises the 14 provided variables (families A, F, G, neither nrc_* nor ctx_*) with the train constants."""
from pathlib import Path

import numpy as np
import pandas as pd

from .config import DATE_COL, ID_COL, SOURCE_COL, TEXT_COL


class SchemaChecker:
    """Checks and repairs the schema of an input file."""

    @staticmethod
    def check(df: pd.DataFrame, log=print) -> tuple[pd.DataFrame, list[str]]:
        """Repairs the input schema: clean_text (or text) required, id created and source "unknown" if absent.

        Parameters: df (file read as is), log (display). Returns (repaired copy, warnings). Non-numeric values of
        the provided variables become missing (neutralised downstream)."""
        warnings = []
        df = df.copy()
        if TEXT_COL not in df.columns:
            if "text" in df.columns:
                df[TEXT_COL] = df["text"]
                warnings.append("clean_text column absent: text column used")
            else:
                raise ValueError("clean_text (or text) column absent: cannot predict without the text")
        df[TEXT_COL] = df[TEXT_COL].fillna("").astype(str)
        if ID_COL not in df.columns:
            df.insert(0, ID_COL, np.arange(len(df), dtype=np.int64))
            warnings.append(f"id column absent: ids created from 0 to {len(df) - 1}")
        if SOURCE_COL not in df.columns:
            df[SOURCE_COL] = "unknown"
            warnings.append('source column absent: source = "unknown"')
        bad = {}
        for c in df.columns:
            if c in (ID_COL, TEXT_COL, "text", DATE_COL, SOURCE_COL) or pd.api.types.is_numeric_dtype(df[c]):
                continue
            num = pd.to_numeric(df[c], errors="coerce")
            n_bad = int((num.isna() & df[c].notna()).sum())
            if n_bad:
                bad[c] = n_bad
            df[c] = num
        if bad:
            warnings.append(f"{len(bad)} column(s) with non-numeric values → missing: "
                            + ", ".join(f"{c} ({n})" for c, n in list(bad.items())[:5]) + ("…" if len(bad) > 5 else ""))
        for w in warnings:
            log(f"[schema] {w}")
        return df, warnings


class TabularFeatures:
    """Tabular variables of the student's head: selection, standardisation, masking.

    Attributes: columns (variable names), mu and sd (mean and standard deviation on the train set, float64).
    Why neither nrc_* nor ctx_*: these columns are part of the pseudo-label (through T0); the student would copy them.
    """

    ALLOWED_FAMILIES = ("A", "F", "G")
    DUPLICATES = {"ctx_high_arousal_fraction"}       # exact duplicate of nrc_A_fraction_above_060

    def __init__(self, columns: list[str] | None = None, mu=None, sd=None):
        """Parameters: columns, mu, sd (None before fitting)."""
        self.columns = columns or []
        self.mu = None if mu is None else np.asarray(mu, np.float64)
        self.sd = None if sd is None else np.asarray(sd, np.float64)

    @staticmethod
    def allowed_columns(dictionary_xlsx: Path, available: list[str]) -> list[str]:
        """Variables allowed for the head.

        Parameters: dictionary_xlsx, provided variable dictionary; available, columns of the train set.
        Returns the variables of families A, F, G that are present, excluding nrc_*, ctx_* and duplicates.
        """
        d = pd.read_excel(dictionary_xlsx, sheet_name="English")
        ok = d[d["Family"].isin(TabularFeatures.ALLOWED_FAMILIES)]["Exact column"].tolist()
        return [c for c in ok if c in available and c not in TabularFeatures.DUPLICATES
                and not c.startswith(("nrc_", "ctx_"))]

    def select(self, df: pd.DataFrame, y: pd.DataFrame, candidates: list[str], k: int = 14,
               max_inter: float = 0.8) -> "TabularFeatures":
        """Selects k variables (train set only).

        Parameters: df, train sample; y, pseudo-label (columns V, A); candidates, allowed variables;
        k, number kept; max_inter, maximum correlation with an already selected variable.
        Rule: ranking by |correlation| with the pseudo-label (maximum over V and A).
        Returns self (columns attribute filled).
        """
        X = df[candidates].astype(np.float64)
        score = pd.concat([X.corrwith(y["V"]).abs(), X.corrwith(y["A"]).abs()], axis=1).max(axis=1)
        chosen = []
        for c in score.sort_values(ascending=False).index:
            if X[c].std() == 0:
                continue
            if all(abs(np.corrcoef(X[c], X[o])[0, 1]) <= max_inter for o in chosen):
                chosen.append(c)
            if len(chosen) == k:
                break
        self.columns = chosen
        return self

    def fit(self, df: pd.DataFrame) -> "TabularFeatures":
        """Learns the mean and standard deviation of the selected variables on the train set. Returns self."""
        X = df[self.columns].to_numpy(np.float64)
        self.mu, self.sd = np.nanmean(X, 0), np.nanstd(X, 0)
        self.sd[self.sd == 0] = 1.0
        return self

    def transform(self, df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, list[str]]:
        """Standardises the variables of a file with the train constants.

        Returns (standardised X float32, per-row "variables absent" indicator, missing columns).
        A missing column → every row in text-only mode; a missing value → that row in text-only mode
        (X = 0 and indicator 1, a regime learned by masking during training).
        """
        missing_cols = [c for c in self.columns if c not in df.columns]
        n = len(df)
        if missing_cols:
            return np.zeros((n, len(self.columns)), np.float32), np.ones(n, np.float32), missing_cols
        X = (df[self.columns].to_numpy(np.float64) - self.mu) / self.sd
        bad = ~np.isfinite(X).all(1)
        X[bad] = 0.0
        return X.astype(np.float32), bad.astype(np.float32), []

    @staticmethod
    def mask_rows(X: np.ndarray, M: np.ndarray, prob: float, seed: int) -> tuple[np.ndarray, np.ndarray]:
        """Training mask: a share `prob` of the rows is switched to "variables absent".

        Why: a file without the provided variables must still be predictable; the student thus learns both
        regimes (with and without variables) in a single model. Returns masked copies (X, M).
        """
        rng = np.random.default_rng(seed)
        hide = rng.random(len(X)) < prob
        X, M = X.copy(), M.copy()
        X[hide] = 0.0
        M[hide] = 1.0
        return X, M

    def as_dict(self) -> dict:
        """Serialisable constants (saved inside the student model)."""
        return {"columns": self.columns, "mu": self.mu.tolist(), "sd": self.sd.tolist()}

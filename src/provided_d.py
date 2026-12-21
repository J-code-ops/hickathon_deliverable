"""Component D_pc1: first principal component of the 50 `glove_mean_*` columns provided by the dataset.

Our code loads no model: it reads these columns. Train constants in option_D.json. Absent columns or a missing
value → NaN on the row, replaced by the frozen mean in FinalBlend (zero contribution)."""
import json
from pathlib import Path

import numpy as np
import pandas as pd


class ProvidedD:
    """Frozen projection of the 50 D columns on their first principal component."""

    D_COLS = [f"glove_mean_{i:02d}" for i in range(50)]

    def __init__(self, mean: np.ndarray, sd: np.ndarray, pc1: np.ndarray):
        """Parameters: mean, sd (train standardisation constants), pc1 (oriented eigenvector)."""
        self.mean, self.sd, self.pc1 = (np.asarray(x, np.float64) for x in (mean, sd, pc1))

    def _z(self, df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        """Standardised variables (n, 50) and mask of complete rows (False everywhere if a column is missing)."""
        if not all(c in df.columns for c in self.D_COLS):
            return np.zeros((len(df), len(self.D_COLS))), np.zeros(len(df), bool)
        X = df[self.D_COLS].apply(pd.to_numeric, errors="coerce").to_numpy(np.float64)
        ok = np.isfinite(X).all(1)
        Z = (np.where(ok[:, None], X, self.mean) - self.mean) / self.sd
        return Z, ok

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        """Value of D_pc1 per row; NaN on rows without the 50 complete columns."""
        Z, ok = self._z(df)
        return np.where(ok, Z @ self.pc1, np.nan)

    @classmethod
    def load(cls, path: Path) -> "ProvidedD":
        """Loads the frozen constants (option_D.json)."""
        j = json.loads(Path(path).read_text())
        assert j["columns"] == cls.D_COLS
        return cls(j["mean"], j["sd"], j["pc1"])

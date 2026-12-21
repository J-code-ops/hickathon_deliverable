"""Calibration for Lin's CCC from the leaderboard scores.

CCC = 2·Cov(y, p) / (τ² + V_p + (ȳ − p̄)²). If p ≈ p̄ + β·u, each score C_i gives a linear equation in
(κ, S = τ² + ȳ², ȳ): (2β_i/C_i)·κ − S + 2·p̄_i·ȳ = V_p,i + p̄_i². Three affine submissions of T0 are enough.
Optimum for a variable u_j: p = ȳ + sign(κ_j)·τ·(u_j − ū_j)/σ_j, with score corr(y, u_j). Computed in float64."""
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from .config import ARTIFACTS


@dataclass
class SubStats:
    """Exact statistics of a submission p on the test set, relative to a variable u.

    Fields: mean (p̄), var (V_p, population variance), beta (Cov(p, u)/Var u).
    """

    mean: float
    var: float
    beta: float


@dataclass
class Moments:
    """Target moments inferred from the leaderboard: ybar (ȳ), tau2 (τ²), kappa (Cov(u_T0, y)), nu (Var u_T0)."""

    ybar: float
    tau2: float
    kappa: float
    nu: float

    @property
    def tau(self) -> float:
        """Target standard deviation τ (NaN if τ² ≤ 0: inconsistent scores)."""
        return float(np.sqrt(self.tau2)) if self.tau2 > 0 else float("nan")

    @property
    def rho(self) -> float:
        """Correlation y–T0, i.e. the highest CCC reachable with calibrated T0."""
        return float(self.kappa / (self.tau * np.sqrt(self.nu)))

    def as_dict(self) -> dict:
        """Readable dictionary (ȳ, τ², κ, ν, τ, ρ_T0)."""
        return {**asdict(self), "tau": self.tau, "rho_T0": self.rho}


class CCCCalibration:
    """CCC and calibration formulas (static methods) and reading of the frozen constants."""

    PATH = ARTIFACTS / "calibration.json"

    @staticmethod
    def ccc(y: np.ndarray, p: np.ndarray) -> float:
        """Lin's CCC (1989): 2·Cov(y, p) / (Var y + Var p + (ȳ − p̄)²), population variances."""
        y, p = np.asarray(y, np.float64), np.asarray(p, np.float64)
        cov = np.mean((y - y.mean()) * (p - p.mean()))
        return float(2 * cov / (y.var() + p.var() + (y.mean() - p.mean()) ** 2))

    @staticmethod
    def solve_moments(C: list[float], stats: list[SubStats], nu: float) -> Moments:
        """(ȳ, τ², κ) from the scores C_i of submissions with known statistics.

        Linear system (one row per submission): (2β_i/C_i)·κ − S + 2·p̄_i·ȳ = V_p,i + p̄_i², S = τ² + ȳ²;
        solved exactly for 3 submissions, by least squares beyond.
        """
        A = np.array([[2 * s.beta / c, -1.0, 2 * s.mean] for c, s in zip(C, stats)], np.float64)
        b = np.array([s.var + s.mean ** 2 for s in stats], np.float64)
        x = np.linalg.solve(A, b) if len(C) == 3 else np.linalg.lstsq(A, b, rcond=None)[0]
        kappa, S, ybar = x
        return Moments(float(ybar), float(S - ybar ** 2), float(kappa), float(nu))

    @staticmethod
    def kappa_of_submission(C_j: float, st: SubStats, m: Moments) -> float:
        """κ_j = Cov(u_j, y) of a variable submitted alone and calibrated, inferred from its score C_j."""
        return float(C_j * (m.tau2 + st.var + (m.ybar - st.mean) ** 2) / (2 * st.beta))

    @staticmethod
    def load(path: Path | None = None) -> dict:
        """Frozen calibration constants (calibration.json): moments per target, final blend, unknown-language fallback."""
        return json.loads(Path(path or CCCCalibration.PATH).read_text())

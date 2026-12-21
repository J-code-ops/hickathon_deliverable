"""Pseudo-label C_clean: one-factor model anchored on T0, per language (training).

x_j = a_j + b_j·F + e_j (b_T0 = 1); English {T0, T5, T2_clean} just identified; French {T0, T6} identified by
assuming the same T0 error variance as in English. Bartlett score F̂ = μ_F + Σ w_j (x_j − μ_j)/Σ w_j b_j,
w_j = b_j/ψ_j, over the teachers present on each row. Fitted once on the train set."""
import numpy as np


class AnchoredFactorCombiner:
    """One-factor model per language, anchored on T0, with absent teachers handled row by row."""

    PSI_MIN = 0.02      # floor ψ_j ≥ 2 % of Var(x_j): avoids an error variance ≤ 0 (Heywood case)

    def __init__(self, anchor: str = "T0", groups: dict[str, list[str]] | None = None):
        """Parameters: anchor (teacher present everywhere), groups (other teachers per language)."""
        self.anchor = anchor
        self.groups = groups or {"en": ["T5", "T2_clean"], "fr": ["T6"]}
        self.params: dict = {}

    def fit(self, df, lang: np.ndarray) -> "AnchoredFactorCombiner":
        """Fits on the train set. Parameters: df (columns f"{d}_{teacher}"), lang ("fr"/"en" per row)."""
        for d in ("V", "A"):
            P = {}
            cols = [self.anchor] + self.groups["en"]
            X = df.loc[lang == "en", [f"{d}_{c}" for c in cols]].to_numpy(np.float64)
            X = X[np.isfinite(X).all(1)]
            C = np.cov(X, rowvar=False)
            # 3 indicators, exact solution: Var F = c01·c02/c12, b1 = c12/c02, b2 = c12/c01
            varF = C[0, 1] * C[0, 2] / C[1, 2]
            b = np.array([1.0, C[1, 2] / C[0, 2], C[1, 2] / C[0, 1]])
            psi = np.maximum(np.diag(C) - b ** 2 * varF, self.PSI_MIN * np.diag(C))
            P["en"] = {"teachers": cols, "mu": X.mean(0).tolist(), "b": b.tolist(), "psi": psi.tolist(), "varF": float(varF)}
            psi0 = float(psi[0])                                     # T0 error variance (assumed the same in French)
            cols = [self.anchor] + self.groups["fr"]
            X = df.loc[lang == "fr", [f"{d}_{c}" for c in cols]].to_numpy(np.float64)
            X = X[np.isfinite(X).all(1)]
            C = np.cov(X, rowvar=False)
            varF = max(C[0, 0] - psi0, self.PSI_MIN * C[0, 0])
            b = np.array([1.0, C[0, 1] / varF])
            psi = np.maximum(np.diag(C) - b ** 2 * varF, self.PSI_MIN * np.diag(C))
            psi[0] = C[0, 0] - varF
            P["fr"] = {"teachers": cols, "mu": X.mean(0).tolist(), "b": b.tolist(), "psi": psi.tolist(), "varF": float(varF)}
            for p in P.values():
                b, psi, vF = np.array(p["b"]), np.array(p["psi"]), p["varF"]
                # reliability ρ²_j = b_j²·Var F / (b_j²·Var F + ψ_j)
                p["rho2"] = (b ** 2 * vF / (b ** 2 * vF + psi)).tolist()
                p["mu_F"] = p["mu"][0]
            self.params[d] = P
        return self

    def transform(self, df, lang: np.ndarray) -> dict[str, np.ndarray]:
        """Pseudo-label per target (T0 scale): Bartlett score over the teachers present on each row."""
        out = {}
        for d, P in self.params.items():
            res = np.full(len(df), np.nan)
            for g, p in P.items():
                m = lang == g
                X = df.loc[m, [f"{d}_{c}" for c in p["teachers"]]].to_numpy(np.float64)
                b, psi, mu = np.array(p["b"]), np.array(p["psi"]), np.array(p["mu"])
                w = b / psi
                ok = np.isfinite(X)
                Z = np.where(ok, X - mu, 0.0)
                # absent teacher (NaN): removed from numerator and denominator, row by row
                res[m] = p["mu_F"] + (Z * w).sum(1) / (ok * w * b).sum(1)
            out[d] = res
        return out

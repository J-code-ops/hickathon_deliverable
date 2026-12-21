"""Speech intensity T7, without any emotion lexicon, on the raw text only.

Six components: "!" and "?" per sentence, capitalised words, repetitions, intensifiers, interruptions.
log(1 + x), then z-score per chamber with the train constants (t7.json; per period for interruptions in the
National Assembly); T7eq = sum of the 6 z-scores (t7eq.json). Arousal variables of the blend and unknown-language fallback."""
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from .text import TextCleaner


class IntensityT7:
    """Intensity score: frozen constants (loaded by load), applied by transform / z_scores / punctuation."""

    COMPONENTS = ["e", "q", "c", "r", "k", "i"]
    PUNCT = ["e", "q", "c", "r"]
    CHAMBERS = ("assemblee", "senat", "uk_commons", "us_congress")
    SIGLES = {"UK", "US", "USA", "EU", "UE", "NHS", "SNCF", "PLF", "PLFSS", "NATO", "OTAN", "UN", "ONU", "GDP", "PIB",
              "TVA", "VAT", "CEO", "MP", "MPS", "BBC", "FBI", "CIA", "IRS", "EPA", "DOD", "VA", "COVID", "SIDA", "AIDS",
              "HIV", "VIH", "RER", "RATP", "EDF", "CSG", "RSA", "SMIC", "PME", "TPE", "CNRS", "INSEE", "OCDE", "OECD",
              "IMF", "FMI", "WTO", "OMC", "CGT", "CFDT", "RN", "LR", "LFI", "PS", "UMP", "UDI", "MODEM", "LREM", "GDR",
              "SNP", "DUP", "LGBT", "PPE", "ISF", "IFI", "CICE", "CAF", "ARS", "HLM", "TGV", "SNCB", "NASA", "NSA",
              "DHS", "HHS", "USDA", "FDA", "SEC", "GAO", "CBO", "OMB", "ICE", "TSA", "FEMA", "ACA", "II", "III", "IV",
              "VI", "VII", "VIII", "IX", "XI", "XII", "XIII", "XIV", "XV", "XVI", "XX", "XXI", "AMENDMENT", "SEC."}
    INTENSIFIERS = {
        "fr": {"très", "vraiment", "absolument", "totalement", "jamais", "scandale", "honte", "inadmissible",
               "inacceptable", "mensonge"},
        "en": {"very", "really", "absolutely", "totally", "never", "outrageous", "disgrace", "shameful",
               "unacceptable", "lie"},
    }
    SENT_RE = re.compile(r"[.!?…]+")
    SPEAKER_RE = re.compile(r"\b(?:Mr|Mrs|Ms|Miss|Dr|Madam|M|Mme)\.?\s+[A-Z][A-Z'’\-]+(?:\s+of\s+[A-Z][a-z]+(?:\s+[A-Z][a-z]+)?)?")
    REPEAT_RE = re.compile(r"!{2,}|\?!|!\?|\.{3,}|…")
    INTERRUPT_RE = re.compile(r"\((?:[^()]*?)(?:Exclamations|Protestations|Applaudissements|Rires|Murmures|Huées|"
                              r"Interruptions?|Brouhaha|Mouvements?)[^()]*\)|\bOrder[!.,]|\bHear,? hear\b|\[Interruption\]",
                              re.IGNORECASE)

    def __init__(self, mode: str = "pca"):
        """Parameter: mode, "pca" (T7: first principal component) or "equal" (T7eq: sum of the z-scores)."""
        self.mode = mode
        self.norm: dict = {}          # {group: {component: [mean, sd]}} learned on the train set
        self.w: list[float] = []
        self.score_mu = 0.0
        self.score_sd = 1.0

    @staticmethod
    def raw_components(text: str, lang: str) -> list[float]:
        """The 6 raw components (before log and z-score) of a text in language `lang` ("fr" or "en")."""
        t = text or ""
        n_sent = max(len(IntensityT7.SENT_RE.findall(t)), 1)
        words = TextCleaner.WORD_RE.findall(t)
        n_w = max(len(words), 1)
        caps_text = IntensityT7.SPEAKER_RE.sub(" ", t)        # capitalised speaker names: not emphasis
        caps = [w for w in TextCleaner.WORD_RE.findall(caps_text) if len(w) >= 3 and w.isupper()
                and w not in IntensityT7.SIGLES]
        low = [w.lower() for w in words]
        rep = len(IntensityT7.REPEAT_RE.findall(t)) + sum(1 for a, b in zip(low, low[1:]) if a == b)
        lex = IntensityT7.INTENSIFIERS.get(lang, IntensityT7.INTENSIFIERS["fr"] | IntensityT7.INTENSIFIERS["en"])
        return [t.count("!") / n_sent, t.count("?") / n_sent, len(caps) / n_w, rep / n_w,
                sum(1 for w in low if w in lex) / n_w, float(len(IntensityT7.INTERRUPT_RE.findall(t)))]

    @staticmethod
    def period(source: pd.Series, date: pd.Series | None) -> np.ndarray:
        """Formatting period of stage directions, in the National Assembly only (≤2007, 2008-2022, ≥2023), otherwise ''."""
        out = np.full(len(source), "", dtype=object)
        if date is None:
            return out
        y = pd.to_datetime(date, errors="coerce").dt.year.to_numpy()
        m = (source.to_numpy() == "assemblee") & np.isfinite(y)
        out[m & (y <= 2007)] = "≤2007"
        out[m & (y >= 2008) & (y <= 2022)] = "2008-2022"
        out[m & (y >= 2023)] = "≥2023"
        return out

    @staticmethod
    def raw(df: pd.DataFrame, block: int = 20_000) -> np.ndarray:
        """log(1 + raw components) of each text, (n, 6) array; language from the chamber."""
        texts = df["clean_text"].fillna("").astype(str).tolist()
        src = df["source"] if "source" in df else pd.Series(["unknown"] * len(df))
        langs = TextCleaner.language_from_source(src).tolist()
        rows = [IntensityT7.raw_components(t, g) for t, g in zip(texts, langs)]
        return np.log1p(np.asarray(rows, np.float64).reshape(-1, 6))

    def _z(self, L: np.ndarray, source: pd.Series | None, per: np.ndarray, cols=COMPONENTS, pooled_only=False) -> np.ndarray:
        """z-scores of the components `cols` with the train constants (per chamber, per period for i, or pooled)."""
        Z = np.zeros((len(L), len(cols)))
        src = source.to_numpy() if source is not None else np.full(len(L), "unknown")
        for j, c in enumerate(cols):
            jj = IntensityT7.COMPONENTS.index(c)
            keys = np.full(len(L), "__pooled__", dtype=object)
            if not pooled_only:
                known = np.isin(src, [k for k in self.norm if k in IntensityT7.CHAMBERS])
                keys[known] = src[known]
                if c == "i":
                    pk = np.array([f"assemblee|{p}" if p else "" for p in per], dtype=object)
                    use = (pk != "") & np.isin(pk, list(self.norm))
                    keys[use] = pk[use]
            for k in np.unique(keys):
                mu, sd = self.norm[k][c]
                m = keys == k
                Z[m, j] = 0.0 if sd == 0 else (L[m, jj] - mu) / sd    # component constant within the group → 0
        return Z

    def z_scores(self, df: pd.DataFrame) -> np.ndarray:
        """The 6 z-scores (n, 6) of a file (blend variables T7_i, T7_c: columns i and c)."""
        src = df["source"] if "source" in df else pd.Series(["unknown"] * len(df))
        return self._z(self.raw(df), src, self.period(src, df.get("date")))

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        """Standardised T7 (or T7eq) score: mean 0, standard deviation 1 on the train set."""
        return ((self.z_scores(df) @ np.asarray(self.w)) - self.score_mu) / self.score_sd

    def punctuation(self, df: pd.DataFrame) -> np.ndarray:
        """Punctuation part (e, q, c, r), pooled normalisation (unknown-language mode: chamber unreliable)."""
        L = self.raw(df)
        Z = self._z(L, None, np.full(len(L), ""), cols=IntensityT7.PUNCT, pooled_only=True)
        return Z @ np.asarray([self.w[IntensityT7.COMPONENTS.index(c)] for c in IntensityT7.PUNCT])

    @classmethod
    def load(cls, path: Path) -> "IntensityT7":
        """Loads the frozen constants (t7.json or t7eq.json)."""
        o = json.loads(Path(path).read_text())
        t = cls(o.get("mode", "pca"))
        t.norm, t.w, t.score_mu, t.score_sd = o["norm"], o["w"], o["score_mu"], o["score_sd"]
        return t

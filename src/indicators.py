"""Structural blend variables and sitting prior: no lexicon read, frozen constants.

Role: describe what sets texts apart without looking at their emotional content (chamber, procedure, date,
length, stage directions, frequent texts, sitting). The CCC is computed on the 4 chambers pooled: part of the
target variance is "between groups", which lexicons capture poorly. Each variable was submitted alone to the
leaderboard (submissions 05 to 13); its weight in the blend comes from these scores.
"""
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from .config import ARTIFACTS, FR_SOURCES
from .text import TextCleaner


class StructuralIndicators:
    """Structural variables (same value for V and A), computed by `compute(name, df)`.

    S_fr (French), S_proc (−1 if procedural formula), S_senat (+1 Senate / −1 National Assembly), S_ukus (+1 Commons /
    −1 Congress), S_2023 (date ≥ 2023), LOGLEN (log of the length), S_freq (text in the frozen list of texts seen
    ≥ 100 times in the test set), D_did (applause − protests, in log)."""

    NAMES = ["S_fr", "S_proc", "S_senat", "S_ukus", "S_2023", "LOGLEN", "S_freq", "D_did"]
    PROC_PATTERNS = [
        r"^la parole est (à|a) ", r"^quel est l'avis", r"^(avis )?(très )?(favorable|défavorable)\b", r"^(il|elle) est défendue?\b",
        r"^(je le|je la|nous le) retire", r"^défendu", r"^l'amendement .* (est|n'est pas) adopté", r"^je mets aux voix",
        r"^(la séance est (levée|ouverte|suspendue|reprise))", r"^personne ne demande (plus )?(à voter|la parole)",
        r"^le scrutin est (ouvert|clos)", r"^il s'agit d'un amendement (rédactionnel|de coordination)",
        r"^(intervention uniquement disponible en vidéo|\(disponible uniquement en vidéo\))", r"^même avis",
        r"^(sagesse|retrait)\b", r"^l'ordre du jour appelle", r"^(je vous remercie|merci),? (monsieur|madame) (le|la) président",
        r"^(will|would) the (hon\.|right hon\.|honourable|minister|gentleman|lady)\b.*give way", r"^i (beg to )?move\b",
        r"^i ask unanimous consent", r"^i suggest the absence of a quorum", r"^i yield( back)?\b", r"^mr\. president,? i (ask|suggest|yield)",
        r"^the (clerk will|question is|ayes have it|noes have it)", r"^order[.!]", r"^madam speaker,? i (yield|move|ask)",
        r"^without objection", r"^i reserve the balance of my time", r"^(question put|division)\b",
    ]
    # Congress: the speaker label ("Mr. REID.", "The SPEAKER pro tempore.") is skipped before the formula
    SPEAKER_PREFIX = (r"^(?:(?:mr|mrs|ms|miss|madam|dr)\.\s+[a-z'’\- ]+?(?:\s+of\s+[a-z]+(?:\s[a-z]+)?)?\.\s*|"
                      r"the\s+(?:speaker|presiding officer|chair|acting president|clerk|president)[a-z ]*"
                      r"(?:\([^)]*\))?\.\s*)?")
    US_START = [r"(mr\.|madam) speaker,? i yield", r"i yield back", r"i yield( myself)?\b", r"i reserve the balance of my time",
                r"i ask unanimous consent", r"without objection", r"the clerk will (report|call the roll|designate)",
                r"the question is on", r"i move to strike the last word", r"the chair recognizes",
                r"(mr\.|madam) president,? i (ask|suggest|yield)", r"i suggest the absence of a quorum", r"is there objection"]
    # formulas accepted anywhere, but only in a short text (≤ 30 words)
    US_ANYWHERE = [r"the gentle(man|woman) from", r"the chair recognizes", r"without objection", r"i yield back",
                   r"i reserve the balance of my time", r"i ask unanimous consent"]
    PROC_RE = re.compile("|".join(f"(?:{p})" for p in PROC_PATTERNS), re.IGNORECASE)
    US_START_RE = re.compile(SPEAKER_PREFIX + "(?:" + "|".join(US_START) + ")", re.IGNORECASE)
    US_ANY_RE = re.compile("|".join(US_ANYWHERE), re.IGNORECASE)
    POS_DID = re.compile(r"\((?:[^()]*?)(?:Applaudissements|Rires|Sourires)[^()]*\)|\[(?:Laughter|Applause)\]|\bHear,? hear\b",
                         re.IGNORECASE)
    NEG_DID = re.compile(r"\((?:[^()]*?)(?:Exclamations|Protestations|Murmures|Huées|Interruptions?|Brouhaha|Vives? "
                         r"réactions?)[^()]*\)|\[Interruption\]|\bOrder[!.,]", re.IGNORECASE)

    def __init__(self, frequent_texts_path: Path = ARTIFACTS / "frequent_texts.json"):
        """Parameter: path of the frozen list of frequent texts (read only if S_freq is requested)."""
        self.frequent_texts_path = frequent_texts_path
        self._frequent: set | None = None

    @staticmethod
    def source(df: pd.DataFrame) -> np.ndarray:
        """Source column (string), "unknown" if absent or missing."""
        return (df["source"] if "source" in df else pd.Series(["unknown"] * len(df))).fillna("unknown").to_numpy()

    @staticmethod
    def is_procedural(texts: pd.Series) -> np.ndarray:
        """True if the text starts with a procedural formula (a priori patterns, case-insensitive)."""
        t = texts.fillna("").str.strip().str.replace("’", "'", regex=False)
        base = t.apply(lambda x: bool(StructuralIndicators.PROC_RE.search(x))).to_numpy()
        us = t.apply(lambda x: bool(StructuralIndicators.US_START_RE.match(x))).to_numpy()
        short = t.str.split().str.len().fillna(0).to_numpy() <= 30
        anyw = t.apply(lambda x: bool(StructuralIndicators.US_ANY_RE.search(x))).to_numpy() & short
        return base | us | anyw

    def compute(self, name: str, df: pd.DataFrame) -> np.ndarray | None:
        """Values of the variable `name` for each row of df (float64).

        Returns None for S_fr when the chamber is unknown everywhere (the variable is then meaningless).
        """
        s = self.source(df)
        if name == "S_fr":
            if (df["source"] == "unknown").all():
                return None
            return df["source"].isin(FR_SOURCES).to_numpy(np.float64)
        if name == "S_proc":
            return -self.is_procedural(df["clean_text"]).astype(np.float64)
        if name == "S_senat":
            return (s == "senat").astype(float) - (s == "assemblee").astype(float)
        if name == "S_ukus":
            return (s == "uk_commons").astype(float) - (s == "us_congress").astype(float)
        if name == "S_2023":
            if "date" not in df:
                return np.zeros(len(df))
            dt = pd.to_datetime(df["date"], errors="coerce")
            return (dt >= "2023-01-01").fillna(False).to_numpy(float)
        if name == "LOGLEN":
            return np.log1p(TextCleaner.n_words(df["clean_text"]))
        if name == "S_freq":
            if self._frequent is None:
                self._frequent = set(json.loads(Path(self.frequent_texts_path).read_text())["texts"])
            return TextCleaner.collapse_spaces(df["clean_text"]).isin(self._frequent).to_numpy(float)
        if name == "D_did":
            t = df["clean_text"].fillna("").astype(str)
            pos = t.map(lambda x: len(self.POS_DID.findall(x))).to_numpy(float)
            neg = t.map(lambda x: len(self.NEG_DID.findall(x))).to_numpy(float)
            return np.log1p(pos) - np.log1p(neg)
        raise KeyError(name)


class SittingPrior:
    """Sitting prior SPRIOR: mean C_clean pseudo-label of the TRAIN speeches of the same sitting.

    Sitting = chamber + date. Frozen value per sitting = chamber mean + n/(n + k)·(sitting mean − chamber mean),
    k = 20 (shrinkage of small sittings); unknown sitting → chamber mean; unknown chamber → global mean.
    One table per target (V, A), work/artifacts/sitting_prior.json.
    """

    def __init__(self, k: float = 20.0):
        """Parameter: k, shrinkage strength (used at fitting time, kept for reference)."""
        self.k = k
        self.table: dict = {}

    @staticmethod
    def sitting_key(df: pd.DataFrame) -> pd.Series:
        """Sitting key "chamber|YYYY-MM-DD" (absent or unreadable date → "chamber|")."""
        d = pd.to_datetime(df["date"], errors="coerce").dt.strftime("%Y-%m-%d") if "date" in df else pd.Series([""] * len(df))
        return pd.Series(StructuralIndicators.source(df), index=df.index) + "|" + d.fillna("").to_numpy()

    def transform(self, df: pd.DataFrame, d: str) -> np.ndarray:
        """Prior value for target d ("V" or "A") on each row (fallback sitting → chamber → global)."""
        t = self.table[d]
        key, src = self.sitting_key(df), StructuralIndicators.source(df)
        v = key.map(t["sitting"]).to_numpy(np.float64).copy()
        hit = np.isfinite(v)
        ch = np.array([t["chamber"].get(s, t["global"]) for s in src])
        v[~hit] = ch[~hit]
        return v

    @classmethod
    def load(cls, path: Path) -> "SittingPrior":
        """Loads the frozen table."""
        o = json.loads(Path(path).read_text())
        sp = cls(o["k"])
        sp.table = o["table"]
        return sp

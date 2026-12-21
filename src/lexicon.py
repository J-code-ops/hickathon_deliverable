"""Human-rated lexicons, applied sentence by sentence (training only).

T5: Warriner et al. (2013), English; T6: FAN (2014) + Bonin et al. (2018), French. Not redistributable:
absent from the deliverable, to be placed in work/external/. Negation: valence reversed in the next 3 words.
Text score = size-weighted mean of the sentences; no recognised word → NaN."""
import re
from pathlib import Path

import numpy as np

from .config import EXTERNAL


class HumanLexicon:
    """Loading of the lexicons and scoring of a text (static methods; lexicons cached)."""

    WARRINER_CSV = EXTERNAL / "warriner" / "BRM-emot-submit.csv"
    FAN_XLSX = EXTERNAL / "fr_norms" / "FAN_Monnier_Syssau_2014.xlsx"
    BONIN_XLSX = EXTERNAL / "fr_norms" / "Bonin_2018_norms.xlsx"
    NEGATORS = {
        "en": {"not", "no", "never", "nobody", "nothing", "none", "neither", "nor", "without", "cannot", "nowhere",
               "hardly", "barely"},
        "fr": {"ne", "n", "pas", "jamais", "rien", "aucun", "aucune", "sans", "ni", "nullement", "guère", "personne"},
    }
    ABBREVIATIONS = {"m", "mm", "mme", "mmes", "mlle", "mr", "mrs", "ms", "dr", "st", "no", "nos", "vs", "etc", "art",
                     "cf", "p", "pp", "sen", "rep", "gen", "gov", "hon", "jr", "sr", "u.s", "e.g", "i.e"}
    SCOPE = 3                                           # a priori choice (not tuned on any target)
    TOKEN_RE = re.compile(r"[^\W\d_]+(?:['’][^\W\d_]+)*|[.!?…]+|\n")
    PAREN_RE = re.compile(r"\([^()]*\)|\[[^\[\]]*\]")
    _cache: dict = {}

    @staticmethod
    def warriner() -> dict[str, tuple[float, float]]:
        """Warriner et al. (2013): English lemmas, V and A on 1-9 mapped to [0,1] by (x − 1)/8."""
        if "warriner" not in HumanLexicon._cache:
            import pandas as pd

            d = pd.read_csv(HumanLexicon.WARRINER_CSV)
            d = d[d["Word"].astype(str).str.match(r"^[a-z]+(?:'[a-z]+)?$")]
            HumanLexicon._cache["warriner"] = {w: ((v - 1) / 8, (a - 1) / 8)
                                               for w, v, a in zip(d["Word"], d["V.Mean.Sum"], d["A.Mean.Sum"])}
        return HumanLexicon._cache["warriner"]

    @staticmethod
    def fr_norms() -> dict[str, tuple[float, float]]:
        """French norms: FAN (1-9 scale) ∪ Bonin 2018 (1-5 scale).

        Bonin is mapped onto the FAN scale by a linear regression on the shared words, both scores are averaged
        when a word is in both, then everything is mapped to [0,1] by (x − 1)/8.
        """
        if "fr_norms" not in HumanLexicon._cache:
            import pandas as pd

            fan = pd.read_excel(HumanLexicon.FAN_XLSX, header=None).iloc[3:, [0, 4, 6]]
            bon = pd.read_excel(HumanLexicon.BONIN_XLSX, header=None).iloc[2:, [0, 6, 8]]
            for d in (fan, bon):
                d.columns = ["w", "V", "A"]
                d["w"] = d["w"].astype(str).str.strip().str.lower().str.replace("’", "'")
                d[["V", "A"]] = d[["V", "A"]].astype(float)
            fan = fan[~fan["w"].str.contains(" ")].dropna().groupby("w").mean()
            bon = bon[~bon["w"].str.contains(" ")].dropna().groupby("w").mean()
            common = fan.index.intersection(bon.index)
            mapped = bon.copy()
            for d in ("V", "A"):
                slope, icpt = np.polyfit(bon.loc[common, d].to_numpy(), fan.loc[common, d].to_numpy(), 1)
                mapped[d] = icpt + slope * bon[d]                 # Bonin (1-5) → FAN scale (1-9)
            both = pd.concat([fan, mapped]).groupby(level=0).mean()
            both = ((both - 1) / 8).clip(0, 1)
            HumanLexicon._cache["fr_norms"] = {w: (float(v), float(a)) for w, v, a in zip(both.index, both["V"], both["A"])}
        return HumanLexicon._cache["fr_norms"]

    @staticmethod
    def lookup_fr(tok: str, lex: dict):
        """Score (V, A) of a French word with a minimal fallback (elision, plural -s/-x, feminine -e, -es); None if absent."""
        if tok in lex:
            return lex[tok]
        if "'" in tok:                              # elision: l'espoir → espoir
            tail = tok.rsplit("'", 1)[1]
            if tail in lex:
                return lex[tail]
            tok = tail
        for cand in ((tok[:-1],) if tok.endswith(("s", "x")) else ()) + \
                    ((tok[:-1],) if tok.endswith("e") else ()) + \
                    ((tok[:-2],) if tok.endswith("es") else ()):
            if cand in lex:
                return lex[cand]
        return None

    @staticmethod
    def lookup_en_lemma(tok: str, lex: dict):
        """Score (V, A) of an English word in a lemma lexicon (plurals, -ed, -ing, -ly, -ies…); None if absent."""
        if tok in lex:
            return lex[tok]
        cands = []
        if tok.endswith("'s"):
            cands.append(tok[:-2])
        if tok.endswith("ies"):
            cands.append(tok[:-3] + "y")
        if tok.endswith("es"):
            cands.append(tok[:-2])
        if tok.endswith("s"):
            cands.append(tok[:-1])
        if tok.endswith("ied"):
            cands.append(tok[:-3] + "y")
        if tok.endswith("ed"):
            cands += [tok[:-2], tok[:-1], tok[:-3] if len(tok) > 4 and tok[-3] == tok[-4] else ""]
        if tok.endswith("ing"):
            cands += [tok[:-3], tok[:-3] + "e", tok[:-4] if len(tok) > 5 and tok[-4] == tok[-5] else ""]
        if tok.endswith("ly"):
            cands.append(tok[:-2])
        for c in cands:
            if c and c in lex:
                return lex[c]
        return None

    @staticmethod
    def tokens(text: str) -> list:
        """Lower-case tokens; None marks a sentence boundary (except the period of an abbreviation)."""
        out, prev = [], None
        for m in HumanLexicon.TOKEN_RE.finditer(text):
            t = m.group(0)
            if t == "\n" or t[0] in ".!?…":
                if t == "." and prev is not None and prev in HumanLexicon.ABBREVIATIONS:
                    continue
                out.append(None)
                prev = None
            else:
                t = t.lower().replace("’", "'")
                out.append(t)
                prev = t
        return out

    @staticmethod
    def negated_flags(toks: list, lang: str) -> list[bool]:
        """True for each word within the scope of a negation (SCOPE words, never across a sentence end)."""
        neg = HumanLexicon.NEGATORS[lang]
        flags, left = [], 0
        for t in toks:
            if t is None:
                left = 0
                flags.append(False)
                continue
            is_neg = t in neg or t.endswith("n't")
            flags.append(left > 0 and not is_neg)
            if is_neg:
                left = HumanLexicon.SCOPE
            elif left > 0:
                left -= 1
        return flags

    @staticmethod
    def sentences(scored: list) -> list[list]:
        """Groups the scored tokens into sentences (None = boundary)."""
        cur, res = [], []
        for t in scored:
            if t is None:
                if cur:
                    res.append(cur)
                    cur = []
            else:
                cur.append(t)
        if cur:
            res.append(cur)
        return res

    @staticmethod
    def score_text(text: str, lang: str, lex: dict, lemma_en: bool) -> tuple[float, float, float, int]:
        """Score (V, A) of a text, coverage (share of recognised words) and number of recognised words.

        A sentence without any recognised word does not enter the mean; a text without any → (NaN, NaN).
        """
        toks = HumanLexicon.tokens(HumanLexicon.PAREN_RE.sub(" ", text))
        flags = HumanLexicon.negated_flags(toks, lang)
        negs = HumanLexicon.NEGATORS[lang]
        look = HumanLexicon.lookup_en_lemma if lemma_en else HumanLexicon.lookup_fr
        scored = [None if t is None else (t, look(t, lex), f) for t, f in zip(toks, flags)]
        words = [s for s in scored if s is not None]
        n_found = sum(s[1] is not None for s in words)
        cov = n_found / len(words) if words else 0.0
        num_v = num_a = den = 0.0
        for ch in HumanLexicon.sentences(scored):
            vs, as_ = [], []
            for t, va, f in ch:
                if va is None or t in negs or t.endswith("n't"):     # negators themselves are not scored
                    continue
                v, a = va
                vs.append(1.0 - v if f else v)                     # negation: v → 1 − v; arousal is not reversed
                as_.append(a)
            if vs:
                # weight = all words of the sentence, recognised or not: mimics the size weighting of the target
                w = len(ch)
                num_v += w * sum(vs) / len(vs)
                num_a += w * sum(as_) / len(as_)
                den += w
        if den == 0:
            return float("nan"), float("nan"), cov, n_found
        return num_v / den, num_a / den, cov, n_found

    @staticmethod
    def score_batch(args) -> list[tuple[float, float, float, int]]:
        """Worker process: args = (texts, language, lexicon name "warriner" or "fr_norms")."""
        texts, lang, name = args
        lex, lemma = (HumanLexicon.warriner(), True) if name == "warriner" else (HumanLexicon.fr_norms(), False)
        return [HumanLexicon.score_text(t, lang, lex, lemma) for t in texts]

    @staticmethod
    def missing_files() -> list[Path]:
        """Lexicon files missing from work/external/ (empty list if everything is there)."""
        return [p for p in (HumanLexicon.WARRINER_CSV, HumanLexicon.FAN_XLSX, HumanLexicon.BONIN_XLSX) if not p.exists()]

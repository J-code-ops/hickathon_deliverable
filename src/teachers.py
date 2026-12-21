"""Teachers: scores built without any true label, then combined into the pseudo-label (training).

T0: provided NRC columns; T5: Warriner (English); T6: FAN + Bonin (French); T2_clean: TF-IDF + Ridge trained
from scratch on EmoBank, applied sentence by sentence to English texts. Teacher absent for a language → NaN."""
from pathlib import Path

import numpy as np
import pandas as pd

from .config import EXTERNAL, T0_COLS
from .lexicon import HumanLexicon
from .text import TextCleaner


class Teacher:
    """Common interface: `name` and score(df) → DataFrame (id, V, A)."""

    name = "?"

    def score(self, df: pd.DataFrame) -> pd.DataFrame:
        """Score (V, A) of each text of df."""
        raise NotImplementedError


class T0Teacher(Teacher):
    """T0: NRC VAD mean of the words of the English translation, computed by the organisers (provided columns)."""

    name = "T0"

    def score(self, df: pd.DataFrame) -> pd.DataFrame:
        """Columns nrc_V_mean and nrc_A_mean (float32)."""
        return pd.DataFrame({"id": df["id"].values, "V": df[T0_COLS["V"]].astype(np.float32).values,
                             "A": df[T0_COLS["A"]].astype(np.float32).values})


class LexiconTeacher(Teacher):
    """Human lexicon by sentences (HumanLexicon) for a single language; other language → NaN."""

    def __init__(self, name: str, lexicon: str, lang: str, workers: int = 2):
        """Parameters: name (T5 / T6), lexicon ("warriner" / "fr_norms"), lang ("en" / "fr"), workers (processes)."""
        self.name, self.lexicon, self.lang, self.workers = name, lexicon, lang, workers

    def score(self, df: pd.DataFrame, block: int = 5_000) -> pd.DataFrame:
        """Score of the texts in the lexicon's language (parallel computation by blocks), NaN for the others."""
        from multiprocessing import Pool

        keep = np.flatnonzero(TextCleaner.language_from_source(df["source"]) == self.lang)
        texts = df["clean_text"].to_numpy()[keep].tolist()
        jobs = [(texts[i:i + block], self.lang, self.lexicon) for i in range(0, len(texts), block)]
        if self.workers > 1 and len(jobs) > 1:
            with Pool(self.workers) as pool:
                rows = [r for b in pool.imap(HumanLexicon.score_batch, jobs, chunksize=1) for r in b]
        else:
            rows = [r for j in jobs for r in HumanLexicon.score_batch(j)]
        out = np.full((len(df), 4), np.nan)
        if rows:
            out[keep] = np.asarray(rows, np.float64)
        return pd.DataFrame({"id": df["id"].values, "V": out[:, 0].astype(np.float32), "A": out[:, 1].astype(np.float32)})


class T5Teacher(LexiconTeacher):
    """T5: norms of Warriner et al. (2013), English texts only."""

    def __init__(self, workers: int = 2):
        """Parameter: workers, number of processes."""
        super().__init__("T5", "warriner", "en", workers)


class T6Teacher(LexiconTeacher):
    """T6: French norms FAN (Monnier & Syssau 2014) + Bonin et al. (2018), French texts only."""

    def __init__(self, workers: int = 2):
        """Parameter: workers, number of processes."""
        super().__init__("T6", "fr_norms", "fr", workers)


class T2CleanTeacher(Teacher):
    """T2_clean: TF-IDF (words + characters) + Ridge trained from scratch on EmoBank, V and A mapped to [0,1] by (v − 1)/4.

    fit(): alpha chosen on the EmoBank dev split, model refitted on train + dev; score(): each sentence
    (parentheses removed) is scored, then averaged with weights = number of words; French texts → NaN.
    """

    name = "T2_clean"
    ALPHAS = (0.3, 1.0, 3.0, 10.0, 30.0)
    EMOBANK_CSV = EXTERNAL / "emobank" / "emobank.csv"

    def __init__(self):
        """Empty model; fit() trains it."""
        self.vec = self.models = None
        self.report: dict = {}

    @staticmethod
    def _vectorizer():
        """TF-IDF words 1-2 (min_df 2) + characters 2-5 (min_df 3, at most 200,000), learned on EmoBank."""
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.pipeline import FeatureUnion

        return FeatureUnion([
            ("word", TfidfVectorizer(analyzer="word", ngram_range=(1, 2), min_df=2, sublinear_tf=True,
                                     lowercase=True, dtype=np.float32)),
            ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=3, sublinear_tf=True,
                                     max_features=200_000, lowercase=True, dtype=np.float32)),
        ])

    def fit(self, emobank_csv: Path = EMOBANK_CSV, log=print) -> dict:
        """Trains on EmoBank. Returns a report (chosen alphas, correlation on the EmoBank test split)."""
        from sklearn.linear_model import Ridge

        eb = pd.read_csv(emobank_csv).dropna(subset=["text"])
        y = (eb[["V", "A"]].to_numpy(np.float64) - 1) / 4
        split = eb["split"].to_numpy()
        tr, dv, te = split == "train", split == "dev", split == "test"
        vec = self._vectorizer().fit(eb.loc[tr, "text"])
        Xtr, Xdv = vec.transform(eb.loc[tr, "text"]), vec.transform(eb.loc[dv, "text"])
        best = {}
        for j, d in enumerate("VA"):
            def r2(p, jj=j):
                """R² = 1 − SSE/SST of the prediction p on the dev split, for target jj."""
                yt = y[dv, jj]
                return 1.0 - np.sum((yt - p) ** 2) / np.sum((yt - yt.mean()) ** 2)
            scores = {a: r2(Ridge(alpha=a).fit(Xtr, y[tr, j]).predict(Xdv)) for a in self.ALPHAS}
            best[d] = max(scores, key=scores.get)
        trdv = tr | dv
        self.vec = self._vectorizer().fit(eb.loc[trdv, "text"])
        X, Xte = self.vec.transform(eb.loc[trdv, "text"]), self.vec.transform(eb.loc[te, "text"])
        self.models = {d: Ridge(alpha=best[d]).fit(X, y[trdv, j]) for j, d in enumerate("VA")}
        self.report = {"alpha": best, **{f"test_r_{d}": float(np.corrcoef(y[te, j], self.models[d].predict(Xte))[0, 1])
                                         for j, d in enumerate("VA")}}
        log(f"[T2_clean] EmoBank : {self.report}")
        return self.report

    def score(self, df: pd.DataFrame, batch: int = 200_000) -> pd.DataFrame:
        """Score of English texts (size-weighted mean of the sentences), NaN for French texts."""
        en = np.flatnonzero(TextCleaner.language_from_source(df["source"]) == "en")
        sents, idx, w = TextCleaner.explode_sentences(df["clean_text"].to_numpy()[en].tolist())
        p = np.empty((len(sents), 2))
        for i in range(0, len(sents), batch):
            X = self.vec.transform(sents[i:i + batch])
            p[i:i + batch, 0] = self.models["V"].predict(X)
            p[i:i + batch, 1] = self.models["A"].predict(X)
        out = np.full((len(df), 2), np.nan)
        out[en] = TextCleaner.aggregate_chunks(p, idx, w, len(en))
        return pd.DataFrame({"id": df["id"].values, "V": out[:, 0].astype(np.float32), "A": out[:, 1].astype(np.float32)})

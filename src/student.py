"""Final student tfidf_v2: hashed TF-IDF (words + characters) + 14 variables → Ridge, trained from scratch.

Words 1-2 and characters 2-5 hashed on 2^20 columns; sublinear tf × idf (learned on the train set, zero under 5
texts), L2 normalisation; standardised variables + absence indicator (masked on 20 % of the examples). Ridge
alpha 1 on the centred pseudo-label, solved by LSQR. The only learned model used at prediction time."""
import time
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp

from .schema import TabularFeatures
from .text import TextCleaner


class LsqrRidge:
    """Ridge without copying the matrix: same algorithm as sklearn Ridge(solver="lsqr", fit_intercept=False).

    scipy lsqr with damp = √alpha and atol = btol = tol, one target at a time, called directly on the float32
    CSR matrix (sklearn would make a copy ≈ 2× larger). Attributes: coef_ (k, n_variables).
    """

    def __init__(self, alpha: float = 1.0, tol: float = 1e-4, max_iter: int | None = None):
        """Parameters: alpha (penalty), tol (lsqr tolerance), max_iter (None = scipy default)."""
        self.alpha, self.tol, self.max_iter = alpha, tol, max_iter
        self.coef_ = None
        self.n_iter_ = []

    def fit(self, X, Y: np.ndarray) -> "LsqrRidge":
        """Fits the coefficients. Parameters: sparse X (n, p) float32; Y (n, k). Returns self."""
        from scipy.sparse.linalg import LinearOperator, lsqr

        Y = np.asarray(Y, np.float64).reshape(len(Y), -1)
        dt = X.dtype
        XT = X.T                                   # transposed view, no copy
        # the vector is cast to float32 rather than the matrix to float64 (no copy of X at each product)
        op = LinearOperator(X.shape, dtype=np.float64,
                            matvec=lambda v: (X @ np.asarray(v, dt).ravel()).astype(np.float64),
                            rmatvec=lambda v: (XT @ np.asarray(v, dt).ravel()).astype(np.float64))
        coefs = []
        for j in range(Y.shape[1]):
            r = lsqr(op, Y[:, j], damp=np.sqrt(self.alpha), atol=self.tol, btol=self.tol, iter_lim=self.max_iter)
            coefs.append(r[0])
            self.n_iter_.append(int(r[2]))
        self.coef_ = np.vstack(coefs)
        return self

    def predict(self, X) -> np.ndarray:
        """Prediction X·coefᵀ, (n, k) array."""
        return np.asarray(X @ self.coef_.T)


class HashedTfidf:
    """Building blocks of the hashed TF-IDF (static methods): hashers, counts, weighting, low-memory stacking."""

    @staticmethod
    def make_hashers(n_word: int = 2 ** 20, n_char: int = 2 ** 20):
        """Two HashingVectorizers (words 1-2, characters 2-5 within words), raw counts in float32."""
        from sklearn.feature_extraction.text import HashingVectorizer

        word = HashingVectorizer(analyzer="word", ngram_range=(1, 2), n_features=n_word, alternate_sign=False,
                                 norm=None, dtype=np.float32, token_pattern=r"(?u)\b\w+\b|[!?…]")
        char = HashingVectorizer(analyzer="char_wb", ngram_range=(2, 5), n_features=n_char, alternate_sign=False,
                                 norm=None, dtype=np.float32)
        return word, char

    @staticmethod
    def hash_block(hashers, texts: list[str]) -> list:
        """Hashed counts of a block of texts: one sparse matrix per analyser."""
        return [h.transform(texts) for h in hashers]

    @staticmethod
    def tfidf_block(counts: list, idf: list) -> sp.csr_matrix:
        """Sublinear tf (1 + log tf) × idf, then L2 normalisation per text; the analysers' matrices side by side."""
        from sklearn.preprocessing import normalize

        out = []
        for X, w in zip(counts, idf):
            X = X.tocsr(copy=True)
            X.data = (1.0 + np.log(X.data)).astype(np.float32)
            X = X @ sp.diags(w.astype(np.float32))
            X.eliminate_zeros()                    # rare columns (idf = 0) dropped
            out.append(normalize(X, norm="l2", copy=False))
        return sp.hstack(out, format="csr", dtype=np.float32)

    @staticmethod
    def vstack_lowmem(parts: list) -> sp.csr_matrix:
        """Stacks CSR blocks into preallocated arrays, freeing each block (peak ≈ 1 matrix + 1 block).

        Same result as scipy.sparse.vstack, which would keep the blocks and the result (peak ≈ 2 matrices).
        """
        nnz = sum(p.nnz for p in parts)
        n_rows, n_cols = sum(p.shape[0] for p in parts), parts[0].shape[1]
        idx_dtype = np.int32 if nnz < 2 ** 31 - 1 else np.int64
        data = np.empty(nnz, np.float32)
        indices = np.empty(nnz, idx_dtype)
        indptr = np.empty(n_rows + 1, np.int64 if idx_dtype == np.int64 else np.int32)
        indptr[0] = 0
        pos = row = 0
        while parts:
            b = parts.pop(0).tocsr()
            k, r = b.nnz, b.shape[0]
            data[pos:pos + k] = b.data
            indices[pos:pos + k] = b.indices
            indptr[row + 1:row + r + 1] = b.indptr[1:] + pos
            pos, row = pos + k, row + r
            del b
        return sp.csr_matrix((data, indices, indptr), shape=(n_rows, n_cols))


class TfidfStudent:
    """Hashed TF-IDF + Ridge student: fit() once on the train set, save()/load(), predict_df() everywhere.

    Learned attributes: idf (2 vectors), ridge (LsqrRidge), ymu (pseudo-label mean), tab (tabular variables
    and their constants), meta (configuration and training report).
    """

    kind = "tfidf"

    def __init__(self, alpha: float = 1.0, min_df: int = 5, n_hash: int = 2 ** 20, ridge_tol: float = 1e-4,
                 normalize: bool = True):
        """Parameters: alpha (Ridge), min_df (idf zero below it), n_hash (columns per analyser),
        ridge_tol (lsqr tolerance), normalize (TextCleaner.normalize_for_student before vectorisation)."""
        self.alpha, self.min_df, self.n_hash, self.ridge_tol, self.normalize = alpha, min_df, n_hash, ridge_tol, normalize
        self.ridge = None
        self.idf = None
        self.tab = TabularFeatures()
        self.ymu = np.zeros(2)
        self.meta: dict = {}

    def _texts(self, df: pd.DataFrame) -> list[str]:
        """Texts of the clean_text column, normalised as in training."""
        texts = df["clean_text"].fillna("").astype(str).tolist()
        return [TextCleaner.normalize_for_student(t) for t in texts] if self.normalize else texts

    def _hash_matrix(self, texts: list[str], workers: int = 1, block: int = 20_000, extra: np.ndarray | None = None):
        """Hashed TF-IDF matrix block by block; `extra` (dense part) is appended to each block before stacking."""
        import joblib

        hashers = HashedTfidf.make_hashers(self.n_hash, self.n_hash)
        idx = list(range(0, len(texts), block))

        def one(i):
            """TF-IDF matrix (and dense part) of the block starting at row i."""
            X = HashedTfidf.tfidf_block(HashedTfidf.hash_block(hashers, texts[i:i + block]), self.idf)
            if extra is not None:
                X = sp.hstack([X, sp.csr_matrix(extra[i:i + block])], format="csr", dtype=np.float32)
            return X
        parts = joblib.Parallel(n_jobs=max(workers, 1))(joblib.delayed(one)(i) for i in idx)
        if len(parts) == 1:
            return parts[0]
        return HashedTfidf.vstack_lowmem(parts)

    def _fit_idf(self, texts: list[str], workers: int, block: int = 20_000) -> None:
        """First pass over the train set: document frequency of each column → smoothed idf (sklearn formula)."""
        import joblib

        hashers = HashedTfidf.make_hashers(self.n_hash, self.n_hash)
        blocks = [texts[i:i + block] for i in range(0, len(texts), block)]

        def dfreq(t):
            """Number of texts of block t in which each hashed column appears (once per text)."""
            return [np.bincount(X.indices, minlength=X.shape[1]) for X in HashedTfidf.hash_block(hashers, t)]
        res = joblib.Parallel(n_jobs=max(workers, 1))(joblib.delayed(dfreq)(b) for b in blocks)
        n = len(texts)
        self.idf = []
        for j in range(2):
            dfr = np.sum([r[j] for r in res], axis=0)
            idf = np.log((1 + n) / (1 + dfr)) + 1.0
            idf[dfr < self.min_df] = 0.0
            self.idf.append(idf.astype(np.float32))

    def _extra(self, df: pd.DataFrame, train_mask: float = 0.0, seed: int = 0):
        """Dense part [standardised variables | indicator] (or None) and report of the absences."""
        info = {"missing_columns": [], "text_only_rows": 0}
        if not self.tab.columns:
            return None, info
        X, M, missing = self.tab.transform(df)
        if train_mask > 0:
            X, M = TabularFeatures.mask_rows(X, M, train_mask, seed)
        info.update(missing_columns=missing, text_only_rows=int(M.sum()))
        return np.hstack([X, M[:, None]]).astype(np.float32), info

    def fit(self, df: pd.DataFrame, y: pd.DataFrame, tab: TabularFeatures, mask_prob: float = 0.2, seed: int = 0,
            teacher: str = "C_clean", workers: int = 1, log=print) -> dict:
        """Trains the student (train set only).

        Parameters: df (clean_text + variables), y (pseudo-label, columns V, A), tab (fitted variables),
        mask_prob (masked share), seed, teacher (pseudo-label name), workers (processes), log.
        Returns a report (number of texts, of variables, durations).
        """
        t0 = time.time()
        self.tab = tab
        texts = self._texts(df)
        self._fit_idf(texts, workers)
        extra, info = self._extra(df, mask_prob, seed)
        X = self._hash_matrix(texts, workers, extra=extra)
        t_vec = time.time() - t0
        Y = y[["V", "A"]].to_numpy(np.float64)
        self.ymu = Y.mean(0)
        self.ridge = LsqrRidge(alpha=self.alpha, tol=self.ridge_tol).fit(X, Y - self.ymu)
        st = {"n_texts": len(df), "n_features": int(X.shape[1]), "nnz": int(X.nnz), "seconds_vectorize": t_vec,
              "seconds_total": time.time() - t0, "masked_rows": info["text_only_rows"]}
        self.meta = {"normalize": self.normalize, "kind": self.kind, "teacher": teacher, "alpha": self.alpha,
                     "vectorizer": "hash", "min_df": self.min_df, "n_hash": self.n_hash,
                     "tab": self.tab.as_dict() if self.tab.columns else None, "mask_prob": mask_prob, "train": st}
        log(f"[student] {len(df):,} texts, {X.shape[1]:,} variables, {X.nnz:,} non-zeros: "
            f"{st['seconds_total']:.0f} s (vectorisation {t_vec:.0f} s)")
        return st

    def predict_df(self, df: pd.DataFrame, workers: int = 1, log=print, chunk: int = 100_000) -> tuple[pd.DataFrame, dict]:
        """Predicts V and A (pseudo-label scale, before calibration).

        Parameters: df (id, clean_text, variables), workers, log, chunk (slice of rows: bounded memory).
        Returns (DataFrame id, V, A; report: missing columns, text-only rows, duration).
        """
        if len(df) > chunk:
            parts, infos = [], []
            for i in range(0, len(df), chunk):
                p, inf = self.predict_df(df.iloc[i:i + chunk], workers, log if i == 0 else (lambda s: None), chunk)
                parts.append(p)
                infos.append(inf)
            info = dict(infos[0])
            info["text_only_rows"] = int(sum(x["text_only_rows"] for x in infos))
            info["inference_seconds"] = float(sum(x["inference_seconds"] for x in infos))
            return pd.concat(parts, ignore_index=True), info
        t0 = time.time()
        extra, info = self._extra(df)
        X = self._hash_matrix(self._texts(df), workers, extra=extra)
        if info["missing_columns"]:
            log(f"[schema] {len(info['missing_columns'])} tabular variable(s) absent "
                f"({', '.join(info['missing_columns'][:5])}{'…' if len(info['missing_columns']) > 5 else ''}): "
                "TEXT-ONLY MODE for every row")
        elif info["text_only_rows"]:
            log(f"[schema] {info['text_only_rows']} row(s) with missing values: text only for these rows")
        p = self.ridge.predict(X) + self.ymu
        out = pd.DataFrame({"id": df["id"].values, "V": p[:, 0], "A": p[:, 1]})
        info["inference_seconds"] = time.time() - t0
        return out, info

    def save(self, path: Path) -> None:
        """Saves the model (joblib): numpy arrays and dictionaries only, no serialised class."""
        import joblib

        Path(path).parent.mkdir(parents=True, exist_ok=True)
        ridge = {"lsqr_coef": np.asarray(self.ridge.coef_), "alpha": self.ridge.alpha, "tol": self.ridge.tol}
        joblib.dump({"word": None, "char": None, "ridge": ridge, "ymu": self.ymu, "idf": self.idf,
                     "meta": self.meta}, path, compress=3)

    @classmethod
    def load(cls, path: Path) -> "TfidfStudent":
        """Reloads a model saved by save(). Returns a student ready to predict."""
        import joblib

        obj = joblib.load(path)
        m = obj["meta"]
        s = cls(m["alpha"], m.get("min_df", 5), m.get("n_hash", 2 ** 20), obj["ridge"]["tol"],
                bool(m.get("normalize", False)))
        r = LsqrRidge(obj["ridge"]["alpha"], obj["ridge"]["tol"])
        r.coef_ = np.asarray(obj["ridge"]["lsqr_coef"])
        s.ridge, s.ymu, s.idf, s.meta = r, obj["ymu"], obj["idf"], m
        if m.get("tab"):
            t = m["tab"]
            s.tab = TabularFeatures(t["columns"], t["mu"], t["sd"])
        return s

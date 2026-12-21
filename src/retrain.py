"""Optional training, on the train set only: teachers → pseudo-label C_clean → student tfidf_v2.

Everything is written to work/retraining/; RESUME skips a step already done. RETRAIN needs x_train_final.csv,
the lexicons and EmoBank; RETRAIN_STUDENTS needs x_train_final.csv (delivered pseudo-label if the teacher step
did not run). Student configuration identical to the delivered model (400,000 texts outside the holdout, fixed seed)."""
import gc
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from .combination import AnchoredFactorCombiner
from .config import ARTIFACTS, FEATURES_DICTIONARY, PSEUDO_NOTE_TRAIN, RETRAIN_DIR, SEED, STUDENT_FILE
from .data import DataLoader
from .lexicon import HumanLexicon
from .schema import TabularFeatures
from .student import TfidfStudent
from .teachers import T0Teacher, T2CleanTeacher, T5Teacher, T6Teacher
from .text import TextCleaner


class Retrainer:
    """Retraining steps; each result is saved to work/retraining/."""

    # frozen holdout: 5 % of the distinct texts, grouped by identical text (a duplicate is never on both sides)
    HOLDOUT_IDS = ARTIFACTS / "holdout_train_ids.npy"

    def __init__(self, loader: DataLoader, resume: bool = True, workers: int = 2, log=print):
        """Parameters: loader (train set), resume (skip the steps already done), workers (processes), log."""
        self.loader, self.resume, self.workers, self.log = loader, resume, workers, log
        self.dir = RETRAIN_DIR

    def _done(self, path: Path) -> bool:
        """True if the step whose result is `path` can be skipped (RESUME and file present)."""
        return self.resume and Path(path).exists()

    @staticmethod
    def train_sample(pool_ids: np.ndarray, n: int, seed: int = SEED) -> np.ndarray:
        """n ids drawn at random (fixed seed) from pool_ids; nested draws (same first n for every n)."""
        rng = np.random.default_rng(seed + 1)          # "+ 1": draw of the delivered model, do not change
        return np.sort(rng.permutation(pool_ids)[:n])

    def prepare_data(self) -> None:
        """Converts x_train_final.csv to parquet (once)."""
        if not self._done(self.loader.parquet_path):
            if not self.loader.csv_path.exists():
                raise FileNotFoundError(f"training: {self.loader.csv_path.name} missing from the deliverable folder")
            self.loader.convert(log=self.log)

    def teachers_and_pseudo_note(self) -> Path:
        """Computes T0, T5, T6, T2_clean on the train set, fits the combination and writes the pseudo-label C_clean.

        Returns the path of the pseudo-label parquet (id, V, A).
        """
        out_path = self.dir / "pseudo_note" / "C_clean__train.parquet"
        if self._done(out_path):
            self.log(f"[training] pseudo-label already computed: {out_path}")
            return out_path
        missing = HumanLexicon.missing_files() + [p for p in [T2CleanTeacher.EMOBANK_CSV] if not p.exists()]
        if missing:
            raise FileNotFoundError("RETRAIN = True needs the lexicons and EmoBank (not redistributable, absent from the deliverable): "
                                    + ", ".join(str(p) for p in missing))
        self.prepare_data()
        df = self.loader.read(["id", "source", "clean_text", "nrc_V_mean", "nrc_A_mean"])
        table = df[["id", "source"]].copy()
        table["lang"] = TextCleaner.language_from_source(table["source"])
        t2 = T2CleanTeacher()
        for tch in (T0Teacher(), T5Teacher(self.workers), T6Teacher(self.workers), t2):
            path = self.dir / "teachers" / f"train_{tch.name}.parquet"
            if not self._done(path):
                t0 = time.time()
                if tch is t2:
                    t2.fit(log=self.log)
                path.parent.mkdir(parents=True, exist_ok=True)
                tch.score(df).to_parquet(path, index=False)          # one file per teacher: resumable (RESUME)
                self.log(f"[training] teacher {tch.name}: {time.time() - t0:.0f} s")
            f = pd.read_parquet(path)
            table[f"V_{tch.name}"], table[f"A_{tch.name}"] = f["V"].to_numpy(np.float64), f["A"].to_numpy(np.float64)
        # anchored on T0: the pseudo-label keeps the T0 scale (the CCC calibration re-stretches it afterwards)
        comb = AnchoredFactorCombiner("T0").fit(table, table["lang"].to_numpy())
        C = comb.transform(table, table["lang"].to_numpy())
        for d in "VA":
            for g in ("en", "fr"):
                p = comb.params[d][g]
                self.log(f"[C_clean] {d}/{g}: reliabilities " + ", ".join(f"{n} {r:.2f}" for n, r in zip(p["teachers"], p["rho2"])))
        out_path.parent.mkdir(parents=True, exist_ok=True)
        (self.dir / "pseudo_note" / "c_clean.json").write_text(json.dumps(comb.params, indent=1))
        pd.DataFrame({"id": table["id"].to_numpy(np.int64), "V": C["V"].astype(np.float32),
                      "A": C["A"].astype(np.float32)}).to_parquet(out_path, index=False)
        return out_path

    def train_student(self, n_train: int = 400_000) -> Path:
        """Trains the tfidf_v2 student on the pseudo-label (train set outside the holdout). Returns the model folder."""
        out_dir = self.dir / "student_tfidf_v2"
        if self._done(out_dir / STUDENT_FILE):
            self.log(f"[training] student already trained: {out_dir}")
            return out_dir
        self.prepare_data()
        note_path = self.dir / "pseudo_note" / "C_clean__train.parquet"
        note_path = note_path if note_path.exists() else PSEUDO_NOTE_TRAIN
        self.log(f"[training] pseudo-label used: {note_path.relative_to(note_path.parents[2])}")
        allowed = TabularFeatures.allowed_columns(FEATURES_DICTIONARY, self.loader.features())
        train = self.loader.read(["id", "clean_text", "source"] + allowed)
        y = pd.read_parquet(note_path)
        # pitfall: the pseudo-label is aligned by position; a reordered train set would silently give a wrong student
        assert (y["id"].to_numpy() == train["id"].to_numpy()).all(), "pseudo-label and train set in a different order"
        train[["V", "A"]] = y[["V", "A"]].to_numpy()
        is_ho = train["id"].isin(np.load(self.HOLDOUT_IDS)).to_numpy()
        reservoir = train.loc[~is_ho, "id"].to_numpy()
        trs = train[train["id"].isin(self.train_sample(reservoir, n_train))].reset_index(drop=True)
        # the 14 variables are chosen on the first 100,000 drawn (a subset of the 400,000), for cost
        sel = train[train["id"].isin(self.train_sample(reservoir, 100_000))]
        tab = TabularFeatures().select(sel, sel[["V", "A"]], allowed).fit(trs)
        holdout = train[is_ho].reset_index(drop=True)
        del train, sel, y                      # freed before vectorisation: peak ≈ 7 GB (Colab ≈ 12 GB)
        gc.collect()
        # configuration of the delivered model: changing any setting gives another model
        st = TfidfStudent(alpha=1.0, min_df=5, n_hash=2 ** 20, ridge_tol=1e-4, normalize=True)
        st.fit(trs, trs[["V", "A"]], tab, mask_prob=0.2, teacher="C_clean", workers=self.workers, log=self.log)
        st.save(out_dir / STUDENT_FILE)
        del trs
        gc.collect()
        # check: student / pseudo-label correlation on the holdout (delivered model: 0.814 for V, 0.821 for A)
        p, _ = st.predict_df(holdout, workers=self.workers, log=lambda m: None)
        corr = {d: round(float(np.corrcoef(p[d], holdout[d])[0, 1]), 4) for d in "VA"}
        (out_dir / "train_report.json").write_text(json.dumps({"train": st.meta["train"], "tab_columns": tab.columns,
                                                                "holdout_corr": corr}, indent=1))
        self.log(f"[training] student: correlation with the pseudo-label on the holdout {corr}")
        return out_dir

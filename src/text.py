"""Text cleaning and splitting, without any learned model (regular expressions only).

Role: every operation on raw text used elsewhere (student, teachers, variables): normalisation before the
student, words, sentences, size-weighted mean of chunks, language from the chamber.
The text is not "cleaned" for the score: the target was computed on the text as is; the only normalisation
(TextCleaner.normalize_for_student) is the one the student was trained with.
"""
import re

import numpy as np
import pandas as pd

from .config import FR_SOURCES


class TextCleaner:
    """Text functions grouped together (static methods, regular expressions, no state).

    Normalisation before the student, words, texts up to whitespace, sentences and size-weighted mean of chunks,
    language from the chamber."""

    WORD_RE = re.compile(r"[^\W\d_]+(?:['’][^\W\d_]+)*")
    # Speaker label at the start of Congress texts ("Mr. REID.", "The SPEAKER pro tempore.")
    US_LABEL_RE = re.compile(r"^\s*(?:(?:Mr|Mrs|Ms|Miss|Madam|Dr)\.\s+[A-Z][A-Z'’\-]+(?:\s+[A-Z][A-Z'’\-]+)*"
                             r"(?:\s+of\s+[A-Z][a-z]+(?:\s+[A-Z][a-z]+)?)?\.\s*|"
                             r"The\s+(?:SPEAKER|PRESIDING OFFICER|CHAIR|ACTING PRESIDENT|CLERK|PRESIDENT|CHAIRMAN)"
                             r"(?:\s+pro\s+tempore)?(?:\s*\([^)]*\))?\.\s*)")
    DIGIT_RE = re.compile(r"\d")
    SPACE_RE = re.compile(r"\s+")
    SENT_END_RE = re.compile(r"[.!?…]+|\n")
    PAREN_RE = re.compile(r"\([^()]*\)|\[[^\[\]]*\]")
    ABBREVIATIONS = {"m", "mm", "mme", "mmes", "mlle", "mr", "mrs", "ms", "dr", "st", "no", "nos", "vs", "etc", "art",
                     "cf", "p", "pp", "sen", "rep", "gen", "gov", "hon", "jr", "sr"}

    @staticmethod
    def normalize_for_student(text: str) -> str:
        """Normalises a text before the student's vectorisation.

        Parameter: text, raw text (None accepted).
        Returns the text without the Congress speaker label, with unified apostrophes, digits replaced by 0 and
        normalised whitespace. Case is kept (capitals and "!" carry intensity).
        """
        t = TextCleaner.US_LABEL_RE.sub("", text or "", count=1)
        t = t.replace("’", "'").replace("‘", "'")
        t = TextCleaner.DIGIT_RE.sub("0", t)
        return TextCleaner.SPACE_RE.sub(" ", t).strip()

    @staticmethod
    def words(text: str) -> list[str]:
        """Words of a text (letters and inner apostrophes; digits and punctuation excluded)."""
        return TextCleaner.WORD_RE.findall(text or "")

    @staticmethod
    def n_words(texts: pd.Series) -> np.ndarray:
        """Number of words of each text of a column (float64, 0 for an empty or missing text)."""
        return texts.fillna("").astype(str).map(lambda t: len(TextCleaner.WORD_RE.findall(t))).to_numpy(np.float64)

    @staticmethod
    def collapse_spaces(texts: pd.Series) -> pd.Series:
        """Texts without leading and trailing whitespace, runs of whitespace reduced to one space."""
        return texts.fillna("").astype(str).str.strip().str.replace(r"\s+", " ", regex=True)

    @staticmethod
    def split_sentences(text: str, drop_parentheses: bool = True) -> list[str]:
        """Splits a text into sentences.

        Parameters: text; drop_parentheses, True to remove parentheses and brackets (stage directions).
        Returns the non-empty sentences. A sentence ends with . ! ? … or a line break, except the period of a
        common abbreviation ("M. Dupont", "Mr. Smith").
        """
        if drop_parentheses:
            text = TextCleaner.PAREN_RE.sub(" ", text)
        out, start = [], 0
        for m in TextCleaner.SENT_END_RE.finditer(text):
            before = text[start:m.start()]
            last = TextCleaner.WORD_RE.findall(before[-12:])
            if m.group(0) == "." and last and last[-1].lower() in TextCleaner.ABBREVIATIONS:
                continue                                   # abbreviation period: not a sentence end
            seg = text[start:m.end()].strip()
            if TextCleaner.WORD_RE.search(seg):
                out.append(seg)
            start = m.end()
        tail = text[start:].strip()
        if TextCleaner.WORD_RE.search(tail):
            out.append(tail)
        return out

    @staticmethod
    def explode_sentences(texts: list[str]) -> tuple[list[str], np.ndarray, np.ndarray]:
        """All the sentences of all the texts.

        Parameter: texts, list of texts.
        Returns (sentences, index of the source text of each sentence, weight = number of words of the sentence).
        """
        sents, idx, w = [], [], []
        for i, t in enumerate(texts):
            for s in TextCleaner.split_sentences(t):
                sents.append(s)
                idx.append(i)
                w.append(len(TextCleaner.WORD_RE.findall(s)))
        return sents, np.asarray(idx, np.int64), np.asarray(w, np.float64)

    @staticmethod
    def aggregate_chunks(scores: np.ndarray, text_index: np.ndarray, weights: np.ndarray, n_texts: int) -> np.ndarray:
        """Score of each text = mean of the scores of its chunks, weighted by their size.

        This is our assumption on how the target was built ("chunks_weighted_mean").
        Parameters: scores (n_chunks, k); text_index, text of each chunk; weights, chunk sizes; n_texts.
        Returns an (n_texts, k) float64 array, NaN for a text without any chunk.
        """
        scores = np.asarray(scores, np.float64).reshape(len(text_index), -1)
        num = np.zeros((n_texts, scores.shape[1]))
        den = np.zeros(n_texts)
        np.add.at(num, text_index, scores * weights[:, None])
        np.add.at(den, text_index, weights)
        with np.errstate(invalid="ignore", divide="ignore"):
            return num / den[:, None]

    @staticmethod
    def language_from_source(source) -> np.ndarray:
        """Language from the chamber: "fr" for assemblee / senat, "en" otherwise (unknown chamber included)."""
        return np.where(pd.Series(source).isin(FR_SOURCES).to_numpy(), "fr", "en")

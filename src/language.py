"""Language detection (simple rules) and the "unknown language" mode.

Role: the code-check file may be in a language the student has never seen (German…). The TF-IDF student,
trained on French and English, would then be meaningless. The language of the file is detected; outside
French / English, the prediction uses components that mean the same thing in every language.
No learning, no external resource: function-word lists written by us.
"""
import re
from collections import Counter

import numpy as np
import pandas as pd

from .config import T0_COLS
from .intensity import IntensityT7
from .text import TextCleaner


class LanguageDetector:
    """Language of a text = language whose function words cover the largest share of its words.

    Small bonus (+0.05) for characters specific to a language (ä ö ü ß → de; ñ ¿ ¡ → es; ã õ → pt;
    œ ç ê… → fr; ò ì → it). Text without any clue → "unknown".
    """

    FUNCTION_WORDS = {
        "fr": "le la les de des du un une et est en que qui dans pour pas ne sur au aux par nous vous il elle ce cette "
              "ces son sa ses mais ou avec sont été être je on leur plus tout très monsieur madame".split(),
        "en": "the of and to in is that for it on with as was be this are by not or have from at which but we you "
              "they he she his her will would should there their been has an mr madam speaker".split(),
        "de": "der die das und ist nicht ein eine zu den von mit sich des auf für im dem auch es an werden aus er "
              "sie wir ich bei nach wird sind noch wie einer über so zum zur herr frau".split(),
        "it": "il lo la gli le di che e è un una per non con del della dei delle nel nella si sono al alla anche "
              "come più questo questa ma ci sia essere ho ha signor presidente".split(),
        "es": "el la los las de que y en un una por con no se del al es para lo como más pero sus su le ya o este "
              "esta sí señor señora presidente".split(),
        "nl": "de het een en van is dat op te in niet zijn voor met die er maar ook aan als wij ik u om bij dit".split(),
        "pt": "o a os as de que e do da em um uma para com não se na no por mais como mas ao dos das senhor".split(),
    }
    CHAR_HINTS = {"de": "äöüß", "es": "ñ¿¡", "pt": "ãõ", "fr": "œçêëîïûù", "it": "òì"}
    SETS = {k: set(v) for k, v in FUNCTION_WORDS.items()}
    LETTERS_RE = re.compile(r"[^\W\d_]+")

    @staticmethod
    def detect(text: str) -> str:
        """Language of a text: "fr", "en", "de", "it", "es", "nl", "pt" or "unknown"."""
        words = [w.lower() for w in LanguageDetector.LETTERS_RE.findall(text or "")]
        if not words:
            return "unknown"
        scores = {k: sum(w in s for w in words) / len(words) for k, s in LanguageDetector.SETS.items()}
        low = (text or "").lower()
        for k, chars in LanguageDetector.CHAR_HINTS.items():
            if any(c in low for c in chars):
                scores[k] += 0.05
        best = max(scores, key=scores.get)
        return best if scores[best] > 0 else "unknown"

    @staticmethod
    def file_language(texts, min_share: float = 0.5) -> tuple[str, dict]:
        """Language of a file.

        Parameters: texts (column of texts); min_share, minimum share of the majority language among recognised
        texts. Returns (majority language, or "mixed" below the threshold, or "unknown"; full breakdown).
        """
        langs = np.array([LanguageDetector.detect(t) for t in texts], dtype=object)
        c = Counter(langs)
        known = {k: v for k, v in c.items() if k != "unknown"}
        share = {k: v / len(langs) for k, v in c.most_common()}
        if not known:
            return "unknown", share
        best = max(known, key=known.get)
        return (best if known[best] / max(sum(known.values()), 1) >= min_share else "mixed"), share


class UnknownLanguageFallback:
    """Prediction outside French / English, without the student, with the frozen calibration constants.

    T0 column present: p = ȳ + sign(κ_T0)·τ·(T0 − T̄0_test)/σ(T0)_test (T0 is computed on an English translation,
    hence comparable across languages). Otherwise: r = frozen combination of punctuation and length,
    p = ȳ + (τ/√ν_r)·(r − r̄_file): the deviation is stretched to the target standard deviation τ."""

    def __init__(self, cal: dict, t7: IntensityT7):
        """Parameters: cal, loaded calibration.json; t7, intensity constants (t7.json)."""
        self.cal, self.t7 = cal, t7

    def text_components(self, df: pd.DataFrame) -> dict[str, np.ndarray]:
        """Components of the "text" variant: P7 (punctuation) and LEN (log of the length)."""
        return {"P7": self.t7.punctuation(df), "LEN": np.log1p(TextCleaner.n_words(df["clean_text"]))}

    def predict(self, df: pd.DataFrame, log=print) -> tuple[dict[str, np.ndarray], dict, dict]:
        """Predicts V and A. Returns ({target: prediction}, {target: mode}, {target: components used})."""
        out, mode, used = {}, {}, {}
        comp = None
        for d in "VA":
            e, c0 = self.cal[d]["exact"], T0_COLS[d]
            if c0 in df.columns and df[c0].notna().all():
                r = self.cal["ref_T0"][d]
                out[d] = e["ybar"] + np.sign(e["kappa"]) * e["tau"] * (df[c0].to_numpy(np.float64) - r["mean"]) / r["sd"]
                mode[d], used[d] = "unknown language: calibrated T0 (frozen centring)", ["T0"]
            else:
                comp = comp or self.text_components(df)
                par = self.cal["fallback"][d]["texte"]          # frozen key of calibration.json ("text" variant)
                Z = np.column_stack([(comp[n] - m) / s for n, m, s in zip(par["names"], par["mu"], par["sd"])])
                r = Z @ np.asarray(par["w"])
                out[d] = e["ybar"] + e["tau"] / np.sqrt(par["nu_ref"]) * (r - r.mean())   # stretched to the sd τ
                mode[d], used[d] = "unknown language, text fallback", list(par["names"])
            log(f"[mode] {d}: {mode[d]}")
        return out, mode, used

# Compliance — Hi!ckathon 7 (valence / arousal of parliamentary speeches)

Delivered model: the one of the final submission (`sub20`), student `tfidf_v2` + calibrated blend of 13 variables
per target.

## 1. No pre-trained model loaded by our code
- Every model is trained **from scratch** on the hackathon data:
  - the hashed TF-IDF + Ridge student (`work/models/student_tfidf_v2`, 16 MB, numpy arrays only);
  - T2_clean (TF-IDF + Ridge on EmoBank, training only);
  - the linear combinations and the CCC calibration.
- Text is split by regular expressions: no learned tokenizer.
- **Search in this folder**, case-insensitive, over the code, the notebooks and the texts (outside this list):
  0 occurrences. Terms searched: `transformers`, `from_pretrained`, `AutoModel`, `AutoTokenizer`,
  `sentence_transformers`, `huggingface`, `hf_hub`, `gensim`, `fasttext`, `spacy`, `torch`, `keras`, `tensorflow`,
  `nltk`, `vader`, `word2vec`, `xlm`, `qwen`, `bert`. The only term "glove" found is part of the names of the
  provided columns `glove_mean_*`.
- **Dependencies** (`requirements.txt`, exact versions): numpy, pandas, pyarrow, scipy, scikit-learn, joblib,
  threadpoolctl, openpyxl. No pre-trained-model library.
- **Imports of the code**: Python standard modules, numpy, pandas, pyarrow, scipy, scikit-learn, joblib, and
  `google.colab` (Drive mount, on Colab only).

## 2. Sources used
- **Columns provided by the dataset**, allowed by the organisers:
  - `nrc_V_mean` and `nrc_A_mean` (T0);
  - 14 variables of families A, F and G (student head);
  - family D: first principal component of the 50 `glove_mean_*` columns, constants fitted on the train set. Our
    code does not load GloVe: it only reads these columns.
- **Human-rated lexicons**, used **at training time only**, to build the C_clean pseudo-label on the train set.
  They are not redistributed and are absent from this folder.
  - Warriner, Kuperman & Brysbaert (2013), English texts.
  - French norms FAN (Monnier & Syssau 2014) and Bonin, Méot & Bugaiska (2018). Research licence, citation
    required.
- **Annotated corpus**: EmoBank (Buechel & Hahn 2017, CC-BY-SA 4.0). Used to train T2_clean from scratch, a
  teacher of the pseudo-label for English.
- **Test set**: used only for inference, and for the means, variances and covariances of the CCC calibration.
  Everything learned is fitted on the train set.

## 3. Scores obtained (leaderboard, CCC rounded to 2 decimals)

| file | V | A | | file | V | A |
|---|---|---|---|---|---|---|
| 01 raw T0 | 0.27 | 0.13 | | 11 date ≥ 2023 | 0.00 | −0.03 |
| 02 T0 ×2.5 | 0.27 | 0.14 | | 12 log length | −0.17 | −0.20 |
| 03 T0 +0.10 | 0.11 | 0.15 | | 13 frequent texts | 0.20 | 0.30 |
| 04 first calibrated student | 0.50 | 0.24 | | 14 intermediate blend | 0.53 | 0.56 |
| 05 sitting prior | −0.07 | 0.04 | | 15 student (arousal) / interruptions | −0.01 | −0.01 |
| 06 stage directions / intensity T7eq | 0.02 | 0.40 | | 16b component D / capitals | 0.08 | −0.04 |
| 07 procedure | 0.01 | 0.28 | | 17 calibrated tfidf_v2 student | 0.49 | 0.25 |
| 08 French | 0.10 | −0.04 | | 19 full blend (13 variables) | **0.55** | **0.58** |
| 09 Senate | 0.04 | −0.05 | | 20 final blend (same variables, refitted) | expected 0.550 | expected 0.581 |
| 10 UK / US | −0.03 | 0.11 | | | | |

## 4. Reproducibility
- `predict.py` and the inference notebook use the same code (`src/`) and reproduce the final submission.
- The student is trained from scratch on the teachers' scores; training it on Google Colab gives an
  equivalent model, not an identical one.

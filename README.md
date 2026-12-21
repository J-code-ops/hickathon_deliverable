# Hi!ckathon 7 — Valence and arousal of parliamentary speeches (deliverable)

A single folder for the whole pipeline, prediction and training. It contains no pre-trained model and no lexicon.
Both notebooks run in Jupyter or on Google Colab (folder copied to Drive).

## How to predict
The trained models are provided (`work/models/`, `work/artifacts/`): **no training is required**.
1. Section 1.2 of `hickathon7_pipeline.ipynb`: set `INPUT_PATH` to the file to predict, in the `x_test_final`
   format (missing, extra or reordered columns are accepted). Default: `example_10000_rows.csv`.
2. "Run all": preprocessing and inference only, about 10 s for 10,000 rows.
3. Output: `outputs/predictions.csv` (`id, valence_chunks_weighted_mean, arousal_chunks_weighted_mean`, values in
   [0,1]). The final message gives the number of rows, the time, the language, the mode and the columns used.

Command line, same code and same result: `python predict.py --input example_10000_rows.csv --output outputs/predictions.csv`

The models in `work/models/` are trained from scratch by our code; they reproduce the final submission (`sub20`)
and are used by default by `hickathon7_pipeline.ipynb` and `predict.py`.

## How to train (optional)
1. Unzip this folder into Google Drive as `MyDrive/hickathon7_deliverable/` and put `x_train_final.csv`
   (provided by the organisers, 1.9 GB, not included) at its root, next to the notebooks.
2. Open `training_pipeline.ipynb` and "Run all". **By default (`RETRAIN = False`) it trains the student from the
   delivered pseudo-label** `work/pseudo_note/C_clean__train.parquet`, on 400,000 texts as the delivered model:
   no lexicon needed. About 1.5 h (measured on Colab; CPU, peak ≈ 7 GB of RAM); `RESUME = True` resumes
   after a disconnection.
3. The teacher step (`RETRAIN = True`, which recomputes the pseudo-label) needs human-rated lexicons that are
   **not provided** (their licences forbid redistribution): see the table below for where to get them and where
   to place them.
4. Everything is written to `work/retraining/`; `work/models/` is never overwritten. To predict with the newly
   trained student: `python predict.py --input example_10000_rows.csv --output outputs/predictions.csv --model work/retraining/student_tfidf_v2`
   (or, in `hickathon7_pipeline.ipynb`, `RETRAIN_STUDENTS = True` and `RESUME = True`).
5. `training_colab_executed.ipynb`, at the root of this folder, is the trace of a full run of this notebook on
   Colab.

Training on Colab gives an **equivalent** model, not an identical one.

**Lexicons for `RETRAIN = True`.** They are human-rated and their licences forbid redistribution: none is in this
folder or in the zip. Download them from the sources below and place them at these paths:

| file to place | source |
|---|---|
| `work/external/warriner/BRM-emot-submit.csv` | Warriner et al. (2013), supplementary material ESM 1, doi:10.3758/s13428-012-0314-x |
| `work/external/fr_norms/FAN_Monnier_Syssau_2014.xlsx` | Monnier & Syssau (2014), supplementary material ESM 2, doi:10.3758/s13428-013-0431-1 |
| `work/external/fr_norms/Bonin_2018_norms.xlsx` | Bonin, Méot & Bugaiska (2018), supplementary material ESM 3, doi:10.3758/s13428-018-1014-y |
| `work/external/emobank/emobank.csv` | EmoBank (Buechel & Hahn 2017), github.com/JULIELab/EmoBank, `corpus/emobank.csv` (CC-BY-SA 4.0) |

The NRC VAD lexicon is not needed: teacher T0 reads the `nrc_V_mean` / `nrc_A_mean` columns provided by the dataset.

## Contents
| item | role |
|---|---|
| `hickathon7_pipeline.ipynb` | inference notebook (executed): settings, toolbox (documented classes), prediction; optional training |
| `training_pipeline.ipynb` | training notebook: teachers → pseudo-label → student, on the train set only |
| `training_colab_executed.ipynb` | copy of the training notebook as executed on Colab (at the root of this folder) |
| `predict.py`, `src/` | same code, from the command line |
| `example_10000_rows.csv` | 10,000 rows drawn at random from `x_train_final` (same columns) |
| `work/models/student_tfidf_v2/` | final student (hashed TF-IDF + Ridge, trained from scratch) |
| `work/artifacts/` | frozen constants: CCC calibration and final blend, intensity T7, sitting prior, component D, frequent texts, holdout |

## documents


- [Scientific paper](scientific_paper.pdf): method and results
- [White Book](whitebook.pdf): societal findings and use cases
- [Maths explained](maths_explained.pdf): proofs of the formulas used
| `work/pseudo_note/C_clean__train.parquet` | train pseudo-label (float32, 869,896 rows, 11 MB), to train the student without the lexicons |
| `Features_dictionary_EN_FR.xlsx` | provided variable dictionary (choice of the student's variables) |
| `requirements.txt` | computing libraries, exact versions |
| `COMPLIANCE.md` | compliance with the rules (no pre-trained model), sources, scores |

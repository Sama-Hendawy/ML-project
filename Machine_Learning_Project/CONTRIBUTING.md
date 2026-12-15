# Contributing / runbook

## Layout and ownership

- `numerical/` - Part A (vehicle prices), `text/` - Part C (SMS spam),
  `images/` - Part B (flowers). Each model family exposes `train.py`, `predict.py`,
  `tuning.py`, `evaluation.py` (the voting ensemble and K-Means have fewer files).
- `evaluation/` - shared metrics and comparison tables. `comparison_table()` lives in
  `evaluation/comparison.py` and is re-exported from `evaluation/metrics.py`.
- `gui/` - Streamlit app; it only loads pickles from `models/` and never retrains.
- `notebooks/<area>/01_eda → 02_preprocessing → 03_modeling_evaluation` generate the
  processed data, saved models and result CSVs. `00_original_*` notebooks are the
  supplied starting points, kept for reference.

## Local setup

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt        # adds pytest for local checks
python -m pytest -q
streamlit run gui/app.py                   # from the project root
```

`pip install -e .` is optional but makes `numerical`, `text`, `images`, `evaluation`
and `gui` importable from anywhere; `gui/app.py` also has a fallback so it works
from a plain checkout.

Saved pickles in `models/` were produced with **scikit-learn 1.9.1**. Loading them with a newer
version (e.g. 1.10) emits `InconsistentVersionWarning`; the smoke tests currently pass, but pin
the version when regenerating artifacts and re-save every pickle together after an upgrade.

## Conventions

- `random_state=42`, stratified 70/15/15 train/validation/test split.
- Fit every learned transformation on training data only; tune on validation; score
  test once. Do not look at test results while choosing hyperparameters.
- **Numbers come from `models/**/model_info.json` and `results/**/test_comparison.csv`.**
  If prose in `README.md` or `reports/` disagrees, fix the prose.
- The flower images are external. Run `python scripts/download_data.py` to see where
  to put them (`data/images/raw/flowers/`); the GUI does not need them.

## Optional follow-up experiments

The `improvements.py` helpers in `numerical/`, `text/` and `images/`, plus
`evaluation/selection.py`, implement log-target regression, negation-aware cleaning
with threshold tuning, PCA on image features and k-fold model selection. They are
**opt-in**: adopting any of them means retraining models, regenerating `models/` and
`results/`, and updating the report. Do not change saved artifacts without re-scoring
the held-out test set.


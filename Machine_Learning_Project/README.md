# Machine Learning Project

Project organized by data type (structure provided by the team repository):

- `numerical/`: Linear Regression and KNN Regression (Part A - CarDekho vehicle prices).
- `images/`: Logistic Regression, KNN Classification and K-Means (Part B - Flowers Recognition).
- `text/`: Logistic Regression, Linear SVM and a voting ensemble (Part C - SMS spam).

## Main folders

- `data/`: raw and processed datasets, separated by data type.
  - `data/numerical/raw/cardekho/` contains the unmodified Kaggle CSVs (including `Car details v3.csv`).
  - `data/numerical/processed/data.npz` contains the prepared train/validation/test arrays.
  - `data/images/` is **not** included in git (it is large). Download the Flowers Recognition
    dataset from `https://www.kaggle.com/datasets/alxmamaev/flowers-recognition` and extract it to
    `data/images/raw/flowers/` before re-running the image notebooks; the saved models in `models/`
    work without it. Processed image features are regenerated in `data/images/processed/` and can
    have up to 12,068 columns. `scripts/download_data.py` prints the download targets.
  - `data/text/raw/sms_spam/` contains the original UCI `SMSSpamCollection` file.
- `notebooks/`: executed EDA / preprocessing / modelling notebooks, grouped by data type and
  image version (`basic`, `three_classes`, `enhanced_three`, `enhanced_five`). The supplied
  starting notebooks are kept as `00_original_part_a_final.ipynb` and
  `notebooks/text/00_original_Text_Classification.ipynb`.
- `evaluation/`: shared regression/classification metrics and model comparison helpers.
- `gui/`: Streamlit app with numerical, image (four model sets) and text tabs.
- `results/`: metrics CSVs and plots for each experiment.
- `models/`: saved models, preprocessors, scalers and mappings (organized by data type).
- `reports/`: consolidated `final_report.md` / `final_report.docx` plus detailed step-by-step
  explanations (`WORK_LOG*.md`).
- `tests/`: automated checks for parsing, features, metrics and saved-model smoke tests.
- `scripts/download_data.py`, `CONTRIBUTING.md`, `pyproject.toml`, `requirements-dev.txt`:
  download helper, runbook, packaging and test dependencies.

## Results summary

| Experiment | Best test result |
| --- | --- |
| Part A - KNN Regressor | RMSE 227,328 / R^2 0.8048 (Linear Regression: MAE 92,867 / R^2 0.8012) |
| Images, 5 classes (basic) | Logistic Regression accuracy 0.5216, KNN 0.4985, K-Means 0.3333 |
| Images, 3 classes (rose/sunflower/tulip) | KNN (cosine) accuracy 0.6383 |
| Images, 3 classes enhanced | Linear SVM accuracy 0.7909, LR 0.7885 |
| Images, 5 classes enhanced | Logistic Regression accuracy 0.6898 |
| Part C - text (SMS spam) | Linear SVM accuracy 0.9856, ensemble 0.9809, LR 0.9797 |

Full tables, tuning curves, confusion matrices and Predicted-vs-Actual plots are in `results/`.
**Source of truth for numbers:** `models/**/model_info.json` and `results/**/test_comparison.csv`;
if prose in `reports/` disagrees with these, the saved artifacts win.

A complete code-level walkthrough, issue list and improvement plan are in
[`PROJECT_EXPLAINED.md`](PROJECT_EXPLAINED.md).

## Getting started

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt     # or requirements.txt for runtime only
python -m pytest -q                     # optional: verify parsing/features/saved models
```

Run the notebooks in order (01 -> 02 -> 03) from their own folders. Every split and model uses
`random_state=42`, and all learned transformations (imputers, scalers, one-hot encoders) are fitted
on the training split only. Hyperparameters are selected on validation; the test set is scored once
at the end.

Launch the GUI from the project root:

```bash
streamlit run gui/app.py
```

The GUI loads the saved objects in `models/`; it never retrains. Large image datasets are not in
git; see the download link above and the notebook README notes. Part C details are in
`reports/WORK_LOG_PART_C.md`.

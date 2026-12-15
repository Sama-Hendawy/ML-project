# Machine Learning Project — Detailed Explanation, Findings & Improvement Plan

This document is a complete, code-level walkthrough of the repository. It is written for a reader
who wants to understand **what the project does, how every part is implemented, what the results
are, what is inconsistent or fragile, and what should be improved next**.

> Scope: everything current as of this commit (`959314e`, "text model improvement"), **plus the
> improvements implemented afterwards** — see section 11 for their status.
> All statements below were verified against the source files, model metadata and result CSVs.
> Where the existing docs disagree with the saved artifacts, this document explicitly calls it out.

---

## 1. At a glance

The repository is a **three-part machine-learning project** plus a **Streamlit demo app**.
Each part follows the same template: EDA notebook → preprocessing/feature notebook → modelling and
evaluation notebook, with reusable Python modules living in top-level source folders and saved
models in `models/`.

| Part | Theme | Dataset | Task | Models | Best saved test result |
| --- | --- | --- | --- | --- | --- |
| **A** | Numerical | CarDekho `Car details v3.csv` (8,128 rows) | Regression: predict `selling_price` | Linear Regression, KNN Regressor | KNN: RMSE 227,328 / R² 0.8048 |
| **B** | Images | Flowers Recognition (4,317 images) | Classification: flower species | Logistic Regression, KNN, K-Means, Linear SVM | Enhanced 3-class SVM: accuracy 0.7909 |
| **C** | Text | UCI SMS Spam Collection (5,572 messages) | Classification: ham vs spam | Logistic Regression, Linear SVM, hard-voting ensemble | Linear SVM: accuracy 0.9856 |

**Global conventions** (stated in `README.md` and `reports/final_report.md`, and honoured in the
notebooks and source modules):

- `random_state = 42` everywhere.
- Stratified 70 % train / 15 % validation / 15 % test split (Part A uses a plain split per report).
- Every learned transformation (imputation, scaling, one-hot encoding, TF-IDF, StandardScaler)
  is **fitted on the training split only** — validation/test are only transformed.
- Hyperparameters are selected on validation; the test set is scored **once** at the end.
- The GUI **never retrains**; it only loads pickles from `models/`.

---

## 2. Repository layout (annotated)

```
Machine_Learning_Project/
├── README.md                     # Short orientation + headline results table
├── requirements.txt              # 16 pip dependencies (no upper bounds, no pytest)
├── .gitignore                    # excludes .venv, pycache, large image data/features
│
├── numerical/                    # PART A source modules (10 .py files)
│   ├── preprocessing.py          #   CSV loading, parsing, feature engineering, ColumnTransformer
│   ├── feature_extraction.py     #   thin wrapper -> prepare_features()
│   ├── linear_regression/        #   train / predict / tuning / evaluation
│   └── knn_regression/           #   train / predict / tuning / evaluation
│
├── text/                         # PART C source modules (11 .py files)
│   ├── preprocessing.py          #   TSV loading, cleaning, stopword removal (NLTK + fallback)
│   ├── feature_extraction.py     #   TfidfVectorizer wrapper
│   ├── logistic_regression/      #   train / predict / tuning / evaluation
│   ├── linear_svm/               #   train / predict / tuning / evaluation
│   └── ensemble/                 #   train only (VotingClassifier)
│
├── images/                       # PART B source modules (14 .py files)
│   ├── preprocessing.py          #   basic features: resize + HOG + HSV histograms
│   ├── feature_extraction.py     #   enhanced features: crop, 2-scale HOG, HSV/LBP/foreground
│   ├── logistic_regression/      #   train / predict / tuning / evaluation
│   ├── knn/                      #   train / predict / tuning / evaluation
│   └── kmeans/                   #   train (cluster→label mapping) / predict / evaluation
│   # NOTE: there is no images/linear_svm/ module — see issue I-5.
│
├── evaluation/                   # Shared metrics (2 .py files)
│   ├── metrics.py                #   evaluate_classifier, plot_confusion_matrix,
│   │                             #   comparison_table, regression_metrics
│   └── comparison.py             #   a *second* comparison_table (see issue I-4)
│
├── gui/                          # Streamlit app (5 .py files)
│   ├── app.py                    #   entry point, 3 tabs, sys.path setup
│   └── pages/
│       ├── numerical_page.py     #   Part A form + predictions
│       ├── image_page.py         #   Part B upload + 4 model sets + auto-detect
│       └── text_page.py          #   Part C text box + predictions
│
├── notebooks/                    # 20 notebooks (4 areas × 01/02/03 + 2 originals)
│   ├── numerical/                #   00_original…, 01_eda, 02_preprocessing, 03_modeling_evaluation
│   ├── text/                     #   00_original…, 01_eda, 02_text_preprocessing, 03_modeling_evaluation
│   └── images/
│       ├── basic/                #   5-class, basic features
│       ├── three_classes/        #   rose/sunflower/tulip, basic features
│       ├── enhanced_three/       #   dandelion/sunflower/tulip, enhanced features
│       └── enhanced_five/        #   5 classes, enhanced features
│
├── data/                         # Only numerical/ and text/ exist locally
│   ├── numerical/raw/cardekho/   #   4 CSVs, including the canonical "Car details v3.csv"
│   ├── numerical/processed/data.npz
│   ├── text/raw/sms_spam/SMSSpamCollection
│   └── text/processed/           #   cleaned_messages.csv, tfidf_data.joblib
│   # NOTE: data/images/ does NOT exist; image dataset/features are gitignored (issue I-2).
│
├── models/                       # Saved pickles + JSON metadata
│   ├── numerical/                #   preprocessor + 2 regressors + config.json + model_info.json
│   ├── text/                     #   vectorizer + 3 classifiers + config + info
│   └── images/
│       ├── basic/                #   LogReg, KNN (~21 MB), K-Means, mapping, scaler, info
│       ├── three_classes/        #   same set for rose/sunflower/tulip
│       ├── enhanced_three/       #   LogReg + Linear SVM + scaler + info
│       └── enhanced_five/        #   same for 5 classes
│
├── results/                      # CSVs + plots for every experiment
├── reports/                      # final_report.md/.docx + 6 WORK_LOG*.md files
└── tests/                        # only README.md — no actual tests (issue I-9)
```

---

## 3. Shared modelling methodology

All three pipelines implement the same disciplined protocol, which is the project's strongest
quality attribute:

1. **Leakage-safe fitting.** `OneHotEncoder`, `SimpleImputer`, `StandardScaler` and
   `TfidfVectorizer` are fitted on training data only. `images/preprocessing.py` explicitly
   documents that resize/HOG/histogram transforms are *fixed* (no statistics learned), so only
   the `StandardScaler` needs train-only fitting.
2. **Train/validation/test discipline.** Validation is used for grid-style tuning; the test set
   is held out until the final scoring call.
3. **Determinism.** `RANDOM_STATE = 42` is passed to splitters, estimators, K-Means and augmentation.
4. **Reproducible artefacts.** Each model family has `train.py`, `predict.py`, `tuning.py`,
   `evaluation.py` (the ensemble and K-Means are exceptions), and metadata is duplicated into both
   `models/**/config.json`/`model_info.json` and the written report.

The generic tuning pattern (e.g. `text/linear_svm/tuning.py`) is a hand-rolled grid search:

```python
for C in C_values:
    model = build_model(C, random_state).fit(X_train, y_train)
    rows.append({"C": C, "val_accuracy": accuracy_score(y_val, model.predict(X_val))})
history = pd.DataFrame(rows)
best_C = float(history.sort_values(["val_accuracy", "C"], ascending=[False, True]).iloc[0]["C"])
return build_model(best_C, random_state).fit(X_train, y_train), history, best_C
```

Tie-breaking is deliberate and consistent: prefer higher validation score, then simpler/more
regularized hyperparameters (smaller C, larger k, etc.).

---

## 4. Part A — Numerical regression (vehicle prices)

### 4.1 Data

- Source: Kaggle *Vehicle Dataset from CarDekho*, canonical file `data/numerical/raw/cardekho/Car details v3.csv`.
- 8,128 raw rows → 6,926 after removing 1,202 exact duplicates; target `selling_price` ranges
  29,999–10,000,000 INR (mean ≈ 638,272).
- Split: 4,848 train / 1,039 validation / 1,039 test (70/15/15).
- Four CSVs coexist in the raw folder (`car data.csv`, `CAR DETAILS FROM CAR DEKHO.csv`,
  `car details v4.csv`, `Car details v3.csv`); only `v3` is documented as canonical.

### 4.2 Preprocessing and feature engineering — `numerical/preprocessing.py`

`load_raw(path)` reads the CSV (accepting a directory → appends the canonical filename).
`prepare_features(frame)` performs:

- `drop_duplicates()`;
- `mileage_unit` extracted from the mileage string (`kmpl` / `km/kg`);
- `mileage`, `engine`, `max_power` parsed to their first numeric value via `parse_number()`
  (which delegates to a small `re_search()` helper that imports `re` on every call);
- `brand` = first token of `name` (the full `name` column is also retained);
- `torque` → two numeric features `torque_nm` and `torque_rpm`, converting `kgm` to Nm with
  factor 9.80665 (`torque_to_features()`);
- original `torque` text kept as a categorical feature.

`build_preprocessor(X_train)` returns a `ColumnTransformer` with:

- numeric: `SimpleImputer(median)` → `StandardScaler`;
- categorical: `SimpleImputer(most_frequent)` → `OneHotEncoder(handle_unknown="ignore", sparse_output=False)`.

Final design matrix: **2,190 columns** (8 numeric + one-hot expansions of 8 categorical including
high-cardinality `name`). `numerical/feature_extraction.py` simply re-exports
`prepare_features()` as `extract_features()`.

### 4.3 Models

| Module | Implementation | Tuning |
| --- | --- | --- |
| `numerical/linear_regression/` | `LinearRegression()` (plain OLS) | `tuning.py` acknowledges "no hyperparameters"; trains once, returns a one-row history |
| `numerical/knn_regression/` | `KNeighborsRegressor(n_jobs=-1)` | grid over k ∈ {1,3,5,7,11,15,21,31} × weights ∈ {uniform,distance}, selecting lowest validation RMSE |
| `evaluation.py` (both) | thin wrapper over `evaluation.metrics.regression_metrics()` | returns MAE / RMSE / R² |

Chosen KNN: **k = 31, weights = distance** (validation RMSE 192,149). The large k compensates
for the noisy, 2,190-dimensional one-hot space.

### 4.4 Results (`models/numerical/model_info.json`)

| Model | MAE (INR) | RMSE (INR) | R² |
| --- | --- | --- | --- |
| Linear Regression | **92,867** | 229,372 | 0.8012 |
| KNN Regressor | 94,243 | **227,328** | **0.8048** |

The models are effectively tied: KNN wins on RMSE/R², Linear Regression on MAE (typical-case
error). Both show the expected fan-shaped residual plot for expensive cars and under-predict the
top of the price range.

---

## 5. Part B — Image classification (flower species)

Part B is the most extensive area: **four parallel experiments** share the same three-notebook
lifecycle but differ in class set and feature richness.

### 5.1 Dataset and variants

- Kaggle *Flowers Recognition*: 4,317 images — daisy 764, dandelion 1,052, rose 784,
  sunflower 733, tulip 984; resized to 128×128 RGB; stratified 3,021/648/648 split.
- No unreadable files were found (logs in `results/images/*/unreadable_images.csv`).

| Variant (notebook folder) | Classes | Feature set | Models |
| --- | --- | --- | --- |
| `basic` | all 5 | HOG (1,764) + HSV hist (32) = **1,796** | LR, KNN, K-Means |
| `three_classes` | rose, sunflower, tulip | same basic features | LR, KNN, K-Means |
| `enhanced_three` | dandelion, sunflower, tulip | **12,068** enhanced features | LR, Linear SVM |
| `enhanced_five` | all 5 | enhanced features | LR, Linear SVM |

Note the two different 3-class label sets — a source of confusion (issue I-6).

### 5.2 Basic features — `images/preprocessing.py`

Fixed, statistics-free transforms:

- `load_rgb()` resizes to `IMG_SIZE = (128,128)` with LANCZOS and scales to [0,1];
- `hog_features()` — grayscale HOG, 9 orientations, 16×16 cells, 2×2 blocks, `L2-Hys`
  (7×7×4×9 = 1,764 values, texture/shape);
- `color_features()` — normalized HSV hue + saturation histograms (16 bins each);
- `extract_features()` concatenates both; `feature_dimension()` probes the length.
- `list_image_paths()` enumerates folder-per-class datasets; `SELECTED_CLASSES` here is
  ("rose", "sunflower", "tulip") (the basic 3-class experiment).

A `StandardScaler` fitted on training features only is saved next to each model.

### 5.3 Enhanced features — `images/feature_extraction.py`

An independent implementation of richer, standard descriptors (documented in
`reports/WORK_LOG_ADVANCED.md`):

- 80 % **centre crop** to suppress background; `augment()` provides deterministic
  `original / flip / rot+12 / rot-12` variants, applied **only** to training images (4× rows);
- two-scale HOG (8×8 and 16×16 cells) with `transform_sqrt=True`;
- joint H/S/V histograms in a 4×4 spatial grid plus global histograms;
- HSV mean/std colour moments and a local-binary-pattern (LBP) texture histogram;
- `Otsu` foreground-mask descriptor (mask occupancy + masked colour histograms/mean);
- `extract_features()` produces 12,068 float32 values; the module re-exports `IMG_SIZE`.

Here `SELECTED_CLASSES = ("dandelion", "sunflower", "tulip")`.

### 5.4 Models and tuning

| Model | Module | Configuration / grid | Chosen |
| --- | --- | --- | --- |
| Logistic Regression | `images/logistic_regression/` | C ∈ {1e-4 … 100}, `lbfgs`, often `class_weight="balanced"` in notebooks | C = 0.001 (basic), 0.0001 (enhanced-5), 0.0003 (enhanced-3) |
| KNN | `images/knn/` | k ∈ {1…21} × weights × cosine/euclidean, `n_jobs=-1` | k=5 or 21, distance, **cosine** |
| K-Means | `images/kmeans/` | n_clusters 5/10/12/15 (basic), 6 (3-class) | 15 / 6 clusters |
| Linear SVM | **notebook only** (enhanced) | `LinearSVC(C=…, max_iter=5000)` in `03_modeling_evaluation.ipynb` | C = 3e-06 (enhanced-5), 0.0003 (enhanced-3) |

`images/kmeans/train.py` fits K-Means *without labels*, then
`map_clusters_to_labels()` assigns each cluster the majority training class; `predict.py` loads
the model + JSON mapping and returns a class name; `evaluation.py` adds a silhouette helper.
`images/logistic_regression/predict.py` exposes `predict_proba()`/`predicted_class()`, which the
GUI uses for confidence bars.

### 5.5 Results (from `models/images/*/model_info.json` and the report)

| Experiment | Best model | Test accuracy | Other models |
| --- | --- | --- | --- |
| 5-class basic | Logistic Regression | **0.5216** | KNN 0.4985, K-Means 0.3333 |
| 3-class basic (rose/sunflower/tulip) | Logistic Regression | **0.6543** | KNN 0.6383, K-Means 0.5346 |
| 3-class enhanced (dandelion/sunflower/tulip) | Linear SVM | **0.7909** | LR 0.7885 |
| 5-class enhanced | Logistic Regression | **0.6898** | Linear SVM 0.6219 |

Key findings documented in `reports/final_report.md`:

- Switching KNN from Euclidean to **cosine** distance was decisive (validation 0.3765 → 0.4877):
  descriptor direction matters more than magnitude for HOG/histograms.
- Strong L2 regularization (very small C) suppresses noisy high-dimensional HOG bins; KNN suffers
  from the curse of dimensionality.
- Main confusions are daisy↔dandelion (small, pale flowers on green backgrounds).
- K-Means is weakest (~chance-plus): clusters track background/lighting more than species; labels
  were never used during its training.
- The like-for-like 5-class comparison improved 0.5216 → 0.6898 with the enhanced pipeline.

---

## 6. Part C — Text classification (SMS spam)

### 6.1 Data and preprocessing — `text/preprocessing.py`

- UCI SMS Spam Collection: 5,572 messages, ham 4,825 (86.6 %) / spam 747 (13.4 %);
  stratified 3,900 / 836 / 836.
- `load_data()` reads the tab-separated file into `label`, `message`, `label_num` (ham=0, spam=1).
- `clean_text()` lowercases, strips HTML tags, removes punctuation/numbers (`[^a-z\s]`) and
  English stopwords. Stopwords come from NLTK, with an **embedded fallback set** if NLTK data is
  unavailable (the code attempts `nltk.download("stopwords")` at import time).
- `text/feature_extraction.py` builds a default `TfidfVectorizer` and fits it on training messages
  only; vocabulary size **6,211**.

### 6.2 Models and results

| Module | Model | Grid | Chosen |
| --- | --- | --- | --- |
| `text/logistic_regression/` | `LogisticRegression(max_iter=1000)` | C ∈ {0.01,0.1,1,5,10} | C = 10 |
| `text/linear_svm/` | `LinearSVC()` | same C grid | C = 10 |
| `text/ensemble/` | `VotingClassifier` (hard) of the two tuned models | — | — |

Test results (`models/text/model_info.json`, 836 messages):

| Model | Accuracy | Macro F1 |
| --- | --- | --- |
| **Linear SVM** | **0.9856** | **0.9678** |
| Voting ensemble | 0.9809 | 0.9564 |
| Logistic Regression | 0.9797 | 0.9539 |

For the best model: ham precision 0.985 / recall 0.999, spam precision 0.990 / recall 0.902.
Spam is nearly linearly separable in TF-IDF space, so the max-margin boundary wins. The
hard-voting ensemble lands between its base models because their errors largely overlap — it does
**not** beat the best single model. Missed spam (≈11–14 messages) is the dominant error, which is
the safer asymmetry for a spam filter.

---

## 7. Shared infrastructure

### 7.1 `evaluation/`

- `metrics.py`: `evaluate_classifier()` returns accuracy, confusion matrix, a per-class DataFrame
  (precision/recall/F1/support), macro and weighted F1; `plot_confusion_matrix()` renders/saves
  annotated matrices; `regression_metrics()` returns MAE/RMSE/R²; `comparison_table()` builds a
  sorted classification table.
- `comparison.py`: a **second** `comparison_table()` that auto-detects classification vs
  regression input and sorts accordingly. Both are used in different notebooks — see issue I-4.

### 7.2 `models/`

Pickles (`joblib`) plus JSON metadata: `config.json` (schema/split info), `model_info.json`
(best hyperparameters + test metrics), `text_config.json`, and `kmeans_mapping.json` for the
cluster→class maps. The GUI validates that all required files exist and raises a helpful error
if the notebooks have not been run.

### 7.3 `results/` and `reports/`

- `results/` holds validation grids (`*_validation.csv`), per-class metrics, `test_comparison.csv`
  and ~25 plots (tuning curves, EDA figures, confusion matrices, predicted-vs-actual).
- `reports/final_report.md` (and `.docx`) is the consolidated narrative; six `WORK_LOG*.md`
  files document each experiment step-by-step.

### 7.4 `gui/`

`gui/app.py` sets up `sys.path` so both `pages` and the source folders are importable, then
renders three Streamlit tabs:

- **Part A** (`numerical_page.py`): 12 input widgets → `prepare_features()` → saved
  preprocessor → both regressors → price metrics. Shows tuned KNN k/weights from `model_info.json`.
- **Part B** (`image_page.py`): upload an image; choose one of four saved model sets **or**
  "Auto-detect (compare all models)". `_predict_one()` extracts features, scales, and returns
  LR/SVM/KNN/K-Means predictions with LR confidence; auto mode picks the most confident result
  with a bonus for `enhanced_three`; a bar chart shows class probabilities; an expander compares
  all versions.
- **Part C** (`text_page.py`): text box → `clean_text()` → saved vectorizer → three classifiers;
  Linear SVM is presented as the final prediction because it was the most accurate.

All pages use `@st.cache_resource` for model loading and wrap prediction in `try/except` with
user-facing errors.

### 7.5 Running the project

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# Run notebooks in order (01 -> 02 -> 03) from their own folders
# to (re)generate processed data and saved models.

streamlit run gui/app.py        # from the project root
```

The GUI works with the saved models in `models/`; the flower image dataset itself is **not**
included locally (it must be downloaded from Kaggle into `data/images/raw/flowers/`).

---

## 8. Issues and inconsistencies found

These are factual problems in the *current* repository, not opinions. Each is referenced by file.

| ID | Issue | Evidence |
| --- | --- | --- |
| **I-1** | **Conflicting 5-class-basic image accuracies.** `README.md:36` says 0.5108 / 0.4923 / 0.3194 and `final_report.md:141` repeats 0.5108 vs 0.4923, but `models/images/basic/model_info.json` and `final_report.md:113-115` say **0.5216 / 0.4985 / 0.3333**. The headline table and the saved artifact disagree. | README, final report, model_info.json |
| **I-2** | **Docs claim the flower data exists locally.** `README.md:14` says `data/images/raw/flowers/` "contains the extracted … folders" and `final_report.md:214` says "raw/processed image data is also in place". In reality `data/` contains only `numerical/` and `text/`; `.gitignore` deliberately excludes the image folders. | README:14, final_report:214, `.gitignore`, `data/` tree |
| **I-3** | **Stale paths in the report.** `final_report.md` points to `part_a_numerical/results/...` and work logs refer to `part_b_images/`, `part_b_images_advanced/`. These directories/files do not exist in the current layout (`results/numerical/...`, `images/...`). | final_report:48-49,58-60; WORK_LOG_ADVANCED.md |
| **I-4** | **Duplicate metrics helpers.** `evaluation/metrics.py` and `evaluation/comparison.py` both define `comparison_table()` with slightly different logic (one keys off `"accuracy"`, the other off the first value and also sorts regression). | both files |
| **I-5** | **Image Linear SVM is notebook-only.** Enhanced models rely on `linear_svm.pkl`, but unlike LR/KNN/K-Means there is no `images/linear_svm/` module with `train/predict/tuning/evaluation.py`. Rebuilding the best model (0.7909) requires running a notebook and reading inline code. | `notebooks/images/enhanced_*/03_modeling_evaluation.ipynb`; `models/images/enhanced_*/` |
| **I-6** | **Two different 3-class label sets** (rose/sunflower/tulip vs dandelion/sunflower/tulip) plus a GUI "Auto-detect" that compares all four sets and returns a single class name — the models are not directly comparable, which can silently mislead users. | `images/preprocessing.py`, `images/feature_extraction.py`, `gui/pages/image_page.py:145-206` |
| **I-7** | **GUI auto-mode dead/fragile code.** `best_proba` and `best_classes` are initialized but never used; the "score" combines uncalibrated LR confidence with hard-coded bonuses (0.02, 0.05), an arbitrary heuristic. | `gui/pages/image_page.py:173,188-197` |
| **I-8** | **High-cardinality / redundant numerical features.** One-hot encoding the full `name` column (plus derived `brand`) creates 2,190 columns, most of them near-unique; unseen car names in the GUI are silently ignored. The target is heavily skewed and the report itself suggests a log transform that was not applied. | `numerical/preprocessing.py:61-96`; `models/numerical/config.json`; final_report:39,68 |
| **I-9** | **No automated tests.** `tests/` contains only `README.md`. No CI config, no `pytest` dependency, no smoke tests for the GUI or model loading. | `tests/`, `requirements.txt` |
| **I-10** | **Minor code smells.** `parse_number()` calls a helper that imports `re` on every call; `torque_to_features()` imports inside the function; `enhanced_five/model_info.json` carries both `best_svm_alpha` and `best_svm_C` set to the same value; `prepare_features()` silently drops duplicate rows on every call. | `numerical/preprocessing.py:29-58`, `models/images/enhanced_five/model_info.json` |
| **I-11** | **Dependency hygiene.** `requirements.txt` has only lower bounds, no Python version pin, no `pytest`; NLTK stopwords are downloaded at import time (network dependency) with a hard-coded fallback. | `requirements.txt`, `text/preprocessing.py:8-16` |

Note: the *model results themselves* are internally consistent in `model_info.json`; the
contradictions are in the prose docs (`README.md`, `final_report.md`). I-1 is the highest-priority
fix because it changes a headline number.

---

## 9. Improvement suggestions (prioritized)

### Priority 1 — Correctness and trust (do first)

1. **Reconcile the 5-class image numbers (I-1).** Decide which run is the final one — the saved
   artifact says 0.5216/0.4985/0.3333, so update `README.md:36` and the discussion at
   `final_report.md:141` to match the CSVs and `model_info.json`. Add a single "source of truth"
   sentence: *numbers come from `models/**/model_info.json` and `results/**/test_comparison.csv`*.
2. **Fix the dataset claims (I-2, I-3).** Change `README.md:14` and `final_report.md:214` to say
   the flower dataset is external and must be downloaded; rewrite `part_a_numerical/...` and
   `part_b_images*/...` paths in the report/work logs to the current `results/` and `images/`
   layout. Optionally add a `scripts/download_data.py` helper with the Kaggle URL.
3. **Add a `images/linear_svm/` module (I-5).** Mirror `images/logistic_regression/`:
   `build_model(C, max_iter=5000)`, `train_model`, `tuning.tune` (C grid from the notebook),
   `predict.py` and `evaluation.py` (LinearSVC has no `predict_proba`, so expose `decision_function`
   if a confidence signal is wanted). Then refactor the two enhanced notebooks to import it.
   This makes the best model reproducible from source, not just from a notebook cell.

### Priority 2 — Engineering quality

4. **Consolidate comparison utilities (I-4).** Keep one `comparison_table()` in `evaluation/comparison.py`
   (or `metrics.py`), delete the duplicate, and update notebook imports. Add a short docstring
   describing the classification vs regression detection.
5. **Automated tests and CI (I-9).** Add `pytest` to `requirements.txt` and a minimal-but-real suite:
   - `parse_number` / `torque_to_features` on tricky strings (`"14.5 kgm@ 4000rpm"`, NaNs);
   - `clean_text` removes HTML/punctuation/stopwords and keeps negation words (after suggestion 8);
   - feature dimensions: basic `feature_dimension() == 1796`, enhanced `== 12068`;
   - `map_clusters_to_labels` handles an empty cluster (falls back to majority label);
   - a GUI smoke test that every `load_assets()` finds its files (skip gracefully if absent);
   - a round-trip test: load each pickle from `models/`, predict on a tiny synthetic sample.
   Add a GitHub Actions workflow running `pytest` on the supported Python version.
6. **Packaging / reproducibility (I-11).** Add `pyproject.toml` with pinned dependency ranges and
   `python = ">=3.10"`, install the project with `pip install -e .`, and remove the `sys.path`
   hacks in `gui/app.py`. Pin the exact versions actually used for the saved features
   (scikit-image, OpenCV, scikit-learn), since HOG/LBP descriptors can shift across versions.

### Priority 3 — Modelling improvements

7. **Better numerical modelling (I-8).**
   - Drop the raw `name` from the one-hot set (keep `brand`) or target-encode it with smoothing
     fitted on train only; this collapses 2,190 columns and should improve both KNN and LR.
   - Train on `log1p(selling_price)` and invert predictions, to address the fan-shaped residuals
     and under-prediction of expensive cars; report metrics back in INR.
   - Replace the single validation split with 5-fold CV on train+validation for KNN's k/weights
     to remove luck from the choice, then score test once.
8. **Text: handle negation and decision threshold (I-11).** Stopword removal currently deletes
   "no"/"not", which can invert meaning ("not a scam"). Keep negation words, or compare both
   configurations on validation. For the final Linear SVM, tune a `decision_function` threshold
   on validation to trade missed spam vs false positives explicitly, instead of defaulting to 0.
   Also try `class_weight="balanced"` and word+char n-grams (`ngram_range=(1,2)`,
   `sublinear_tf=True`) — usually a few more points of spam recall.
9. **Images: tame the 12,068-dimension feature space.** Add `PCA(whiten=True)` or variance-based
   feature selection fitted on the augmented training features only, with the number of
   components chosen on validation. This should reduce overfitting and KNN cost; the KNN pickle
   alone is ~21 MB. The enhanced models would then also benefit from the modular SVM above.
10. **Cross-validation and uncertainty.** Where fast enough (text, numerical linear models),
    report 5-fold CV mean ± std for the selected hyperparameters, and bootstrap confidence
    intervals for the headline test accuracies. This turns "0.5216 vs 0.5108" style questions
    into statistically meaningful statements.
11. **Make GUI comparison honest (I-6, I-7).** In auto mode, show the class set of the winning
    model before displaying the label, and disable comparison across incompatible class sets
    (or group results by class set). Replace the arbitrary confidence bonuses with a documented
    rule, e.g. always prefer the highest-accuracy model *for the selected class set* when its
    confidence exceeds a validation-derived threshold. Remove the unused `best_proba`/`best_classes`
    variables.

### Priority 4 — Documentation and maintenance

12. **Refresh the docs.** After Priority 1 fixes, add a short "Results & artifact map" table to
    `README.md` linking each headline number to its CSV/model_info source, and archive the stale
    `00_original_*` notebooks under `notebooks/archive/` with a one-line explanation.
13. **Add a `CONTRIBUTING.md` / runbook.** Document the notebook order per area, where each saved
    artefact is written.
    Keep the contribution table in `final_report.md` as the record of ownership.
14. **Small clean-ups (I-10).** Move `import re` to the top of `numerical/preprocessing.py`
    (drop the `re_search` indirection or inline the regex), remove the duplicate `best_svm_alpha`
    key, and make `prepare_features()`'s deduplication explicit/optional (`drop_duplicates=False`
    parameter) so callers control it.

### Suggested execution order

```
I-1/I-2/I-3 (docs truth)  →  I-5 + #5 (SVM module + tests)  →  #4/#6 (dedupe, packaging)
   →  #8/#7 (text + numerical modelling)  →  #9/#10 (image features + CV)  →  #11 (GUI honesty)
   →  #12/#13/#14 (polish)
```

---

## 10. Bottom line

This is a well-structured, methodologically careful ML project: the train/validation/test
discipline, leakage-safe transformations, modular `train/predict/tuning/evaluation` layout,
detailed work logs and fully offline GUI are all genuinely strong. The most valuable next steps are
**not** new algorithms — they are (1) making the documentation agree with the saved results,
(2) moving the best-performing image SVM out of notebooks into the reusable module structure, and
(3) adding a small test suite so the parsing, feature dimensions and saved models can be verified
automatically. After that, the modelling suggestions (log-target regression, negation-aware
TF-IDF with threshold tuning, PCA on image features and cross-validated hyperparameters) offer the
clearest path to better and more defensible numbers.

---

## 11. Update — improvements implemented in this checkout

The issues and suggestions above were the *starting point*. Most of them have now been applied:

| Item | Status | What changed |
| --- | --- | --- |
| I-1 | **Fixed** | `README.md` and the discussion in `reports/final_report.md` now use 0.5216 / 0.4985 / 0.3333, matching `models/images/basic/model_info.json`. README adds a "source of truth" note pointing at the saved artifacts. |
| I-2 | **Fixed** | README and final report now state the flower dataset is external; `scripts/download_data.py` prints sources and target directories. |
| I-3 | **Fixed where it matters** | Stale result paths in `final_report.md` now point to `results/numerical/...`; each `WORK_LOG*.md` gained a short path-mapping note (the historical narrative was left intact). |
| I-4 | **Fixed** | `evaluation/comparison.py` is the single `comparison_table()`; `evaluation/metrics.py` re-exports it, so old notebook imports still work. |
| I-5 | **Fixed** | New `images/linear_svm/` (`train`, `tuning`, `predict`, `evaluation`) covering **both** notebook estimators: `LinearSVC` (enhanced_three, C grid) and `SGDClassifier(loss="hinge")` (enhanced_five, alpha grid). The two enhanced notebooks now import `tune_svm` instead of defining inline grids; `model_info.json` files gained `svm_estimator` and lost the duplicate `best_svm_C` key in `enhanced_five`. |
| I-6, I-7 | **Fixed** | GUI auto mode ranks by saved test accuracy with LR confidence as a tie-break (no arbitrary 0.02/0.05 bonuses), shows the winning class set, sorts results by score and removes the unused `best_proba`/`best_classes` variables. |
| I-8 | **Partly addressed** | `drop_raw_name()` in `numerical/improvements.py` and `LogTargetRegressor` provide opt-in fixes, but the **saved models were not retrained**, so headline numbers are unchanged. |
| I-9 | **Fixed** | 22 tests under `tests/` (parsing, feature dimensions, metrics, helpers, saved-model smoke tests), `requirements-dev.txt`, and `.github/workflows/tests.yml`. All 22 pass locally. |
| I-10 | **Fixed** | `import re` moved to module scope, `re_search()` simplified, `prepare_features(frame, drop_duplicates=True)` makes deduplication explicit, duplicate metadata key removed. |
| I-11 | **Partly addressed** | NLTK stopwords now fall back to the embedded set even when offline download fails; `pyproject.toml` pins `requires-python >=3.10` and mirrors dependencies. Version *upper* bounds are still intentionally open. |
| #4–#6, #12–#13 | **Fixed** | Single comparison helper, `pyproject.toml` (editable install verified), guarded `sys.path` fallback in `gui/app.py`, and a new `CONTRIBUTING.md` runbook. |
| #7–#10 | **Opt-in helpers added** | `evaluation/selection.py` (k-fold grid search), `numerical/improvements.py`, `text/improvements.py` (negation-aware cleaning + decision-threshold tuning), `images/improvements.py` (PCA pipeline). None changes saved artifacts — adopting them requires retraining and re-scoring. |

**Verification performed after the changes:** 22/22 pytest tests pass; all 20 notebooks validate
with `nbformat`; every `.py` file compiles; all 19 source modules (including the three GUI pages)
import cleanly; `pip install -e . --no-deps` succeeds. Loading the pickles emits
`InconsistentVersionWarning` because they were saved with scikit-learn 1.9.1 while the current
environment has 1.10 — predictions still work, and this is documented in `CONTRIBUTING.md`.

**Deliberately not done:** retraining models. Changing the log-target, TF-IDF or PCA
configurations would invalidate every number in `models/**/model_info.json` and the report, and
the flower dataset is not available locally. The new helpers are ready for that follow-up but the
published results remain the saved ones.

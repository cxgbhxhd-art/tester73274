# Hotel-Booking-ML

End-to-end machine learning on the City Hotel (H2) booking dataset for CSE382:
ADR regression, IsCanceled classification, booking-segment clustering, PCA and LDA,
hyperparameter tuning, a leakage audit, saved inference artifacts, a command-line
interface and a Streamlit application.

**Prediction point.** We predict at booking confirmation; anything unknown then is excluded.

## Repository

https://github.com/Mohamedbassam25/Hotel-Booking-ML

Submitted commit: fae03e4

## Team

| Member | GitHub | Ownership |
|---|---|---|
| Youssef Amr | [Eng-Youssef-Amr-Abdelrahman](https://github.com/Eng-Youssef-Amr-Abdelrahman) | ADR regression (`src/regression`), shared results recorder (`src/evaluation/record.py`), tests |
| Youssef Elnaggar | [Yousef-Elnaggar](https://github.com/Yousef-Elnaggar) | IsCanceled classification (`src/classification`) |
| Mohamed Fawzy | [hsjsbsbsbbsgg](https://github.com/hsjsbsbsbbsgg) | Clustering (`src/clustering`) and the Streamlit application (`src/app`) |
| Ziad | [Zeyad-Ibrahem](https://github.com/Zeyad-Ibrahem) | Shared metrics (`src/evaluation/metrics.py`), tuning engine (`src/tuning`), `config.yaml`, command line (`src/inference/cli.py`), final test and split-gap analysis, README |
| Mohamed Bassam | [Mohamedbassam25](https://github.com/Mohamedbassam25) | Data pipeline (`src/data`, `src/preprocessing`), leakage audit, PCA and LDA (`src/features`), inference and artifact fitting (`src/inference/predict.py`, `fit_artifacts.py`) |

The full write-up is in [`report/REPORT.md`](report/REPORT.md). Each folder in `src/` has a `NOTES.md` with the decisions and numbers for that part.

## Quick start

Python 3.11 to 3.13 (tested on 3.13). The fitted models are committed to the repository, so a
clone runs the application straight away. From a terminal:

```
git clone https://github.com/Mohamedbassam25/Hotel-Booking-ML.git
cd Hotel-Booking-ML
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python main.py app
```

On macOS or Linux activate with `source .venv/bin/activate`. The application opens in the
browser at http://localhost:8501. It loads the saved pipelines in `artifacts/` and never
retrains when a booking is scored.

From the submission ZIP (which leaves the fitted `.joblib` files out, as the brief asks), extract it,
open a terminal in the extracted folder, create the environment the same way, then run once:

```
python main.py train --task all
python main.py app
```

`train --task all` builds the data files, the baselines, the clustering results and every artifact
(models, PCA and LDA) from the committed tuning results; it takes a few minutes. A ZIP run therefore fits new
artifacts, and `python main.py final-test` then reports that the committed test results belong to
the committed build: that is expected, and the test split is not scored again.

## Command line

| Command | What it does |
|---|---|
| `python main.py analyze` | dataset summary and the list of figures |
| `python main.py train --task data` | the data pipeline: clean, engineer, split, cap, EDA figures |
| `python main.py train --task regression` / `classification` / `clustering` | baseline models and the saved model for one task |
| `python main.py train --task all` | data pipeline, baselines, clustering and all artifacts |
| `python main.py tune --task regression` / `classification` / `clustering` | hyperparameter search for every model of a task |
| `python main.py evaluate --task all` | every comparison table and the best tuning settings |
| `python main.py compare --task all` | rebuild and print the baseline versus tuned tables |
| `python main.py audit` | leakage audit with its 8 hard checks |
| `python main.py final-test` | the one-time test result of the deployed artifacts |
| `python main.py cluster` | the deployed five-segment K-Means model |
| `python main.py predict --task all` | ADR, cancellation probability and segment for one booking |
| `python main.py predict --task all --lead-time 120 --adults 3 --country-group USA` | the same for a booking you describe |
| `python main.py predict --template` | print a booking as JSON; edit it and pass it back with `--input booking.json` |
| `python main.py app` | the Streamlit application |

## Full reproduction, in order

Run from the repository root with the virtual environment active. Times are from a
two-core machine and will differ; steps 9 to 12 were re-timed on a single-core machine after the
candidate models were added, and SVR and SVC account for most of their cost.

| Step | Command | Writes | Time |
|---|---|---|---|
| 1 | `python src/data/load_data.py` | prints shape, types, missing values | seconds |
| 2 | `python src/data/inspect_data.py` | prints duplicates, ranges, cardinality | seconds |
| 3 | `python src/data/clean_data.py` | `data/H2_clean.csv` | seconds |
| 4 | `python src/data/features.py` | `data/H2_features.csv` | seconds |
| 5 | `python src/preprocessing/split.py` | `data/X_train.csv`, `X_test.csv`, `y_train.csv`, `y_test.csv`, `y_adr_train.csv`, `y_adr_test.csv` | seconds |
| 6 | `python src/preprocessing/outliers.py` | capped `X_train.csv` and `X_test.csv`, `data/outlier_caps.json` | seconds |
| 7 | `python src/data/eda.py` | EDA figures in `outputs/figures/` | seconds |
| 8 | `python src/preprocessing/audit.py` | leakage audit, 8 hard checks | seconds |
| 9 | `python src/regression/baseline.py` | 7 baseline rows in `outputs/results_regression.csv` | about 2 min |
| 10 | `python src/classification/baseline.py` | 8 baseline rows in `outputs/results_classification.csv` | about 3 min |
| 11 | `python src/regression/tune.py` | 7 tuned rows, `outputs/tuning/regression_*.json` | about 15 min |
| 12 | `python src/classification/tune.py` | 8 tuned rows, `outputs/tuning/classification_*.json` | about 25 min |
| 13 | `python src/evaluation/compare_supervised.py` | `outputs/comparison_regression.*`, `comparison_classification.*` | seconds |
| 14 | `python src/regression/plots.py` and `python src/classification/plots.py` | regression and classification figures | under 1 min |
| 15 | `python src/clustering/baseline.py` | K-Means search on all 40,852 training rows, elbow figure | under 1 min |
| 16 | `python src/clustering/hierarchical.py` | agglomerative search on the 5,000-row sample, dendrogram | under 1 min |
| 17 | `python src/clustering/gmm.py` | Gaussian mixture search on the same sample | under 1 min |
| 18 | `python src/clustering/kmeans_sample_check.py` | K-Means on the same 5,000-row sample, for a like-for-like comparison | seconds |
| 19 | `python src/clustering/compare.py` then `python src/evaluation/compare_clustering.py` | 6 clustering rows and the comparison table | seconds |
| 20 | `python src/clustering/artifacts.py` | `artifacts/kmeans.joblib`, the deployed K-Means (k = 5), needed by step 21 | seconds |
| 21 | `python src/clustering/clusters_profile.py` then `python src/clustering/pca_clusters.py` | segment profile, PCA cluster figure | seconds |
| 22 | `python src/features/dimred.py` then `python src/features/dimred_compare.py` | PCA variance figure, original vs PCA vs LDA table | about 3 min |
| 23 | `python src/inference/fit_artifacts.py` | `artifacts/*.joblib` (models, PCA, LDA), `metadata.json`, `dimred_metadata.json`, `defaults.json` | about 40 s |
| 24 | `python src/evaluation/split_gap.py` | `outputs/split_gap.csv` (training split only) | about 2 min |
| 25 | `python src/evaluation/final_test.py` | shows the one-time test result; after step 23 it reports that the result belongs to the committed build | seconds |
| 26 | `python -m pytest -q` | 22 tests; with no fitted models 7 skip, and after a refit the check that the test results belong to the current models skips | about 10 s |

Steps 3 to 6 must run in that order: `split.py` rebuilds the split files from scratch, so
running it after `outliers.py` removes the caps. If the order breaks, start again at step 3.
Expected after step 5: 51,066 rows, 40,852 train and 10,214 test, 30.8% cancellations in both.

Step 23 changes the artifacts' `fitted_at` stamp. `final_test.py` then refuses to reuse the old
test numbers and asks for `--new-artifacts`, so a test result can never describe a model other
than the one the application serves, and the test split is never used to choose anything.

## Results

All cross-validation numbers are chronological 5-fold on the training split only (each fold
trains on earlier bookings and validates on later ones). Test numbers come from one run per
artifact build on the locked 20% split; the builds are listed under the final test below.

ADR regression (selection: lowest tuned MAE)

| Model | MAE baseline | MAE tuned | RMSE tuned | R2 tuned |
|---|---|---|---|---|
| LinearRegression | 22.28 | 22.28 | 39.37 | 0.325 |
| DecisionTreeRegressor | 24.11 | 21.02 | 40.24 | 0.295 |
| RandomForestRegressor | 19.31 | 18.62 | 37.42 | 0.390 |
| KNeighborsRegressor | 22.97 | 22.11 | 40.77 | 0.276 |
| SVR (5,000-row fit sample) | 22.34 | 18.18 | 36.90 | 0.407 |
| XGBRegressor | 18.20 | 17.91 | 38.20 | 0.365 |
| **MLPRegressor** | 18.40 | **17.89** | 36.36 | 0.425 |

SVR builds an n x n kernel matrix while it fits, so it is fitted on a seeded 5,000-row sample of
each fold's training rows (`src/tuning/sample_fit.py`); every fold still predicts all its
validation rows, so its row is scored on the same 38,606 bookings as the others.

IsCanceled classification (selection: highest tuned F1 for the cancellation class)

| Model | F1 baseline | F1 tuned | Recall tuned | Precision tuned | ROC-AUC tuned |
|---|---|---|---|---|---|
| LogisticRegression | 0.499 | 0.571 | 0.694 | 0.485 | 0.754 |
| DecisionTreeClassifier | 0.506 | 0.571 | 0.695 | 0.484 | 0.756 |
| **RandomForestClassifier** | 0.556 | **0.599** | 0.654 | 0.553 | 0.784 |
| GaussianNB | 0.516 | 0.516 | 0.679 | 0.416 | 0.666 |
| KNeighborsClassifier | 0.519 | 0.522 | 0.491 | 0.558 | 0.739 |
| SVC | 0.509 | 0.570 | 0.689 | 0.485 | 0.737 |
| XGBClassifier | 0.572 | 0.580 | 0.533 | 0.636 | 0.783 |
| MLPClassifier | 0.543 | 0.565 | 0.566 | 0.563 | 0.770 |

Selected: RandomForestClassifier (highest tuned F1, 0.599, 0.019 ahead of XGBoost, which leads
accuracy, precision and PR-AUC; the rule in `config.yaml` is F1).

Clustering (silhouette; eligible only if the smallest cluster holds at least 1% of rows)

| Algorithm | Baseline | Tuned | Deployed |
|---|---|---|---|
| K-Means (all 40,852 rows) | k = 5: 0.2329 | k = 2: 0.2588 | **k = 5**, chosen on the inertia elbow so the segments can be described |
| K-Means (5,000-row sample, for comparison) | k = 5: 0.2290 | k = 2: 0.2614 | |
| Agglomerative, ward (5,000-row sample) | k = 5: 0.1825 | k = 2: 0.2702 | no |
| Gaussian mixture (5,000-row sample) | full, 5: 0.1222 (not eligible) | spherical, 3: 0.2611 | no |

On the same 5,000 rows the three algorithms' best settings lie within 0.01 of each other, so no
algorithm is declared the winner on silhouette.

PCA and LDA (tuned classifiers): PCA with 21 components (95.3% of the variance) and LDA with one
component both lower F1 and ROC-AUC against the original features, so the deployed models use the
original features. Table: `outputs/comparison_dimred.md`. The fitted PCA and LDA pipelines are saved as
`artifacts/pca.joblib` and `artifacts/lda.joblib`.

Final test of the deployed models (10,214 bookings)

| Model | Test result | Chronological CV | Shuffled CV on train |
|---|---|---|---|
| MLPRegressor (current build) | MAE 13.97, RMSE 20.12, R2 0.744 | MAE 17.89 | MAE 13.82 |
| RandomForestRegressor (previous build) | MAE 10.63, RMSE 22.10, R2 0.691 | MAE 18.62 | MAE 10.69 |
| RandomForestClassifier | F1 0.680, recall 0.753, ROC-AUC 0.865 | F1 0.599 | F1 0.676 |
| K-Means, k = 5 | silhouette 0.2304 | silhouette 0.2329 on train | |

The deployed regression model is the MLP, chosen by the cross-validation rule before the test split
was scored. On the test rows the previous forest has the lower MAE (10.63 against 13.97) while the
MLP has the lower RMSE and the higher R2; the choice was not revisited after seeing that, because a
test score is never used to select a model.

The test split is random, so it mixes the same months as the training data; shuffled
cross-validation reproduces the test level (`outputs/split_gap.csv`). The chronological numbers are
the realistic estimate for future bookings.

The test split was scored twice in total. The first run (`outputs/final_test_results_previous_build.csv`,
regression MAE 10.62, classification F1 0.680) scored an earlier build of the models fitted before the
outlier caps; the second run is the official one for the models the application serves. No model,
setting or threshold was changed between the runs or chosen from either. Details:
`src/evaluation/NOTES.md`, section 8.3.

## Leakage controls

- Removed before any model: `ReservationStatus`, `ReservationStatusDate` (the outcome),
  `AssignedRoomType` (known at check-in), `BookingChanges` (after booking), `DepositType` (Non Refund
  bookings are 97% cancelled, so it behaves like an outcome record); `DaysInWaitingList` is dropped by
  every model; `IsCanceled` and `ADR` live only in their target files.
- Every imputer, scaler, encoder, PCA and LDA is inside a Pipeline, so it is fitted on each fold's
  training rows only. Folds are chronological on the booking date.
- `python main.py audit` runs 8 hard checks, including that the week rule used for new bookings
  reproduces every row of the raw file, that the country grouping is the same when
  counted on training rows only and that no script other than the allowed five names the test files.
- New bookings get the H2 file's own week number (weeks start on Sunday, week 1 holds 1 January) and are
  clipped at the same training caps before scoring (`src/inference/predict.py`).
- Known limitations are listed in `report/REPORT.md`, section 13.

## Project structure

```
Hotel-Booking-ML/
├── main.py                  entry point for every command
├── config.yaml              seed, folds, paths, models and selection rules
├── requirements.txt
├── data/H2.csv              the raw City Hotel file (generated files are gitignored)
├── src/
│   ├── data/                load, inspect, clean, feature engineering, EDA
│   ├── preprocessing/       split, outlier caps, shared preprocessor, leakage audit
│   ├── features/            PCA and LDA
│   ├── regression/          ADR models, tuning, plots, training
│   ├── classification/      IsCanceled models, tuning, plots, training
│   ├── clustering/          K-Means, agglomerative, GMM, comparison, profiles
│   ├── tuning/              shared RandomizedSearchCV runner with chronological folds
│   ├── evaluation/          metrics, results recorder, comparisons, split gap, final test
│   ├── inference/           CLI, artifact fitting, single-booking prediction
│   └── app/                 Streamlit application
├── artifacts/               fitted models, PCA and LDA pipelines and their metadata (.joblib left out of the ZIP)
├── outputs/                 result tables, tuning searches, figures
├── report/REPORT.md         the project report
└── tests/                   22 pytest tests
```

## Submission ZIP

The brief asks for the source without fitted models. After every member has pushed, the
coordinator records the commit and builds the ZIP from a clean copy:

```
git pull --no-edit
python -c "import subprocess,re,pathlib;sha=subprocess.check_output(['git','rev-parse','--short','HEAD'],text=True).strip();p=pathlib.Path('README.md');p.write_text(re.sub(r'^Submitted commit: .*','Submitted commit: '+sha,p.read_text(encoding='utf-8'),count=1,flags=re.M),encoding='utf-8');print(sha)"
git add README.md
git commit -m "readme: record the submitted commit"
git push
git archive --format=zip --output=../Hotel-Booking-ML.zip HEAD -- . ":(exclude)artifacts/*.joblib"
```

`git archive` packs exactly the committed files, so the virtual environment, the generated
`data/` files and the fitted `.joblib` pipelines stay out of the ZIP. The pipelines are
recreated with `python src/inference/fit_artifacts.py`.

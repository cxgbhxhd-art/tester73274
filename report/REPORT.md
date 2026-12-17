# CSE382 Project Report: City Hotel Booking Demand

Regression of the average daily rate (ADR), classification of cancellations (IsCanceled) and
unsupervised segmentation of bookings, on the City Hotel (H2) dataset.

Repository: https://github.com/Mohamedbassam25/Hotel-Booking-ML

Every number in this report is printed by a script in the repository and is saved in `outputs/`
or `artifacts/metadata.json`. The section notes in `src/*/NOTES.md` hold the full detail.

## 1. Objective and dataset

The task is a complete machine learning system on the City Hotel file H2 from António, Almeida
and Nunes (Data in Brief, 2019): 79,330 bookings, 31 source variables, arrivals from July 2015 to
August 2017. H2 is used alone; H1 (Resort Hotel) is never merged. Three tasks share one pipeline:

- Task A, regression: predict `ADR`, the average daily rate of a booking.
- Task B, classification: predict `IsCanceled`, whether the booking will be cancelled.
- Task C, clustering: find booking segments without using any outcome.

Source labels are kept exactly as in the article. The engineered columns map one to one to them:
`ArrivalMonth` from `ArrivalDateMonth`, `TotalNights = StaysInWeekendNights + StaysInWeekNights`,
`TotalGuests = Adults + Children + Babies`, `IsFamily = Children + Babies > 0`,
`HasAgent = Agent is not NULL`, `CountryGroup` = `Country` kept for the 10 most frequent countries,
`Other` for the rest.

## 2. Data understanding and preprocessing

Data understanding (`src/data/load_data.py`, `inspect_data.py`, `eda.py`):

- 79,330 rows by 31 columns, 25,902 exact duplicate rows, raw cancellation rate 41.7%.
- Missing values: `Children` 4 and `Country` 24 empty cells; `Agent` and `Company` store the text
  `NULL`, and `Company` is 95% NULL. `Country` has 166 codes and `Agent` 224 identifiers.
- Unusual values: 167 bookings with no guests, 1,208 with `ADR` <= 0, one `ADR` of 5,400 (median
  99.9). Count columns are strongly right-skewed: `LeadTime` up to 629 days,
  `StaysInWeekNights` up to 41, `PreviousBookingsNotCanceled` up to 72, `DaysInWaitingList` up to 391.
- Text values arrived padded with spaces (for example `"BB       "`), so all text is stripped.
- Figures: `outputs/figures/adr_hist.png`, `leadtime_hist.png`, `corr_matrix.png`,
  `cancel_by_segment.png`.

Cleaning and features (`clean_data.py`, `features.py`):

| Step | Rows | Reason |
|---|---|---|
| Raw file | 79,330 | |
| Remove bookings with no guests | 79,163 | not a real stay |
| Remove `ADR` <= 0 | 78,092 | impossible price (1,071 left after the step above) |
| Remove duplicate booking features | 51,066 | 27,026 rows whose every feature repeats an earlier row |

`Company` is dropped (95% missing), `Agent` becomes `HasAgent`, `Children` missing becomes 0,
`Country` missing becomes `Unknown`. Duplicates are removed on the engineered features with the
target excluded, so a booking that appears many times (typically a group block) counts once and
cannot sit on both sides of the split. For 200 feature patterns (1,675 rows) that occur with both
outcomes, the first row is kept; this is recorded as a known limitation. The cancellation rate
moves from 42.2% to 30.8% because the removed repeats were 63.9% cancelled and 80% of them were
Groups or Offline TA/TO bookings, the block reservations that repeat identically.

Split and scaling (`split.py`, `outliers.py`, `pipeline.py`):

- 80/20 split stratified on `IsCanceled`, seed 42: 40,852 training and 10,214 test rows, 30.8%
  cancellations in both. `ADR` leaves X here and is stored as the regression target.
- Six count columns are capped at the training 99th percentile (for example `LeadTime` at 336,
  `StaysInWeekNights` at 7); `ADR` is not capped. The caps are saved and reused at prediction time.
- `build_preprocessor(X)`: median imputation and `StandardScaler` for the numeric columns,
  most-frequent imputation and `OneHotEncoder(handle_unknown="ignore")` for the categorical
  columns. For the 25 model inputs (19 numeric, 6 categorical) it produces 58 columns. It is always the first step of a Pipeline,
  so it is refitted on the training part of every fold.

## 3. Prediction point and leakage audit

Prediction point: we predict at booking confirmation; anything unknown then is excluded. The same
rule decides the inputs of all three tasks.

| Column | Decision | Reason |
|---|---|---|
| `ReservationStatus`, `ReservationStatusDate` | removed | they record the outcome itself |
| `AssignedRoomType` | removed | assigned at check-in |
| `BookingChanges` | removed | changes happen after confirmation |
| `DaysInWaitingList` | not used by any model | waiting days accrue after the request |
| `DepositType` | removed | 97% of Non Refund training bookings are cancelled, the opposite of what a non-refundable deposit means, so the value behaves like an outcome record |
| `IsCanceled` | target only | stored in `y_*.csv`; never a feature, not even for clustering |
| `ADR` | regression target; not an input of either supervised model | `split.py` removes it from X; the clustering uses it (clipped) as a description of the booking |
| all other columns | used | booking details and guest history known at confirmation |

Indirect leakage and how it is blocked:

- Preprocessing, PCA and LDA are fitted inside each fold (Pipeline), never on the full data.
- Cross-validation is chronological on the booking date (arrival date minus `LeadTime`): each fold
  trains on earlier bookings and validates on later ones, so no model learns from the future.
- Tuning uses the same folds on the training split only; the test split plays no part in any choice.
- `CountryGroup` is counted before the split; the audit recounts it on training rows only and gets
  the same 10 countries.
- New bookings are prepared like training rows: the H2 file numbers weeks from Sunday with week 1
  holding 1 January (16 June 2016 is week 25, ISO week 24), and `predict.py` uses that rule, which
  reproduces all 79,330 raw rows; inputs are clipped at the training caps.
- `python main.py audit` runs 8 hard checks (target and outcome columns absent from X, post-booking
  columns absent, no constant column, the country grouping, the week rule, and that only `split.py`,
  `outliers.py`, `audit.py`, the self-check in `pipeline.py` and `final_test.py` name the test files).
  All 8 pass.

## 4. Experimental protocol

- Seed 42 everywhere (`config.yaml`); 5 chronological folds from `TimeSeriesSplit` over booking
  days. The first block of bookings is only ever training data, so 38,606 of the 40,852 rows are
  scored. Metrics are computed once on all pooled validation predictions.
- Shared metrics (`src/evaluation/metrics.py`): MAE, MSE, RMSE, R2 for regression; accuracy,
  precision, recall and F1 for the cancellation class, ROC-AUC, PR-AUC and the confusion matrix for
  classification.
- Shared recorder (`src/evaluation/record.py`): every baseline and tuned row is written to
  `outputs/results_<task>.csv` with its settings, CV description and total fit time.
- Tuning (`src/tuning/search.py`): `RandomizedSearchCV` on the same chronological folds, the
  scoring and selection rule read from `config.yaml` (regression: minimise MAE; classification:
  maximise F1). Every search writes all tried settings and scores to `outputs/tuning/`.
- Baseline means library defaults (plus `max_iter` raised only so the solver converges); tuned
  means the best setting of the search, refitted and scored on the same folds as the baseline.
- SVR and SVC build an n x n kernel matrix while they fit, so all 40,852 rows would need about
  13 GB. `src/tuning/sample_fit.py` fits them on a seeded 5,000-row sample of each fold's training
  rows and still predicts every validation row, so those two rows are scored on the same 38,606
  bookings as the rest of their table and remain comparable; the sample size is `sampled_fit.rows`
  in `config.yaml`.

## 5. Task A: ADR regression

Inputs: the 25 columns known at confirmation (`DaysInWaitingList` dropped). Target: `ADR` from
`data/y_adr_train.csv`.

| Model | Search space | Tried |
|---|---|---|
| LinearRegression | `fit_intercept`, `positive` | 4 of 4 |
| DecisionTreeRegressor | `max_depth`, `min_samples_leaf`, `min_samples_split`, `max_features` | 25 of 210 |
| RandomForestRegressor | `n_estimators`, `max_depth`, `min_samples_leaf`, `max_features` | 12 of 144 |
| KNeighborsRegressor | `n_neighbors`, `weights`, `p` | 6 of 16 |
| SVR (RBF kernel, 5,000-row fit sample) | `C`, `epsilon`, `gamma` | 6 of 36 |
| XGBRegressor | `n_estimators`, `max_depth`, `learning_rate`, `subsample`, `min_child_weight` | 10 of 144 |
| MLPRegressor | `hidden_layer_sizes`, `alpha`, `learning_rate_init` | 6 of 24 |

| Model | Stage | MAE | RMSE | R2 |
|---|---|---|---|---|
| LinearRegression | baseline | 22.28 | 39.37 | 0.325 |
| LinearRegression | tuned | 22.28 | 39.37 | 0.325 |
| DecisionTreeRegressor | baseline | 24.11 | 43.75 | 0.167 |
| DecisionTreeRegressor | tuned | 21.02 | 40.24 | 0.295 |
| RandomForestRegressor | baseline | 19.31 | 39.60 | 0.317 |
| RandomForestRegressor | tuned | 18.62 | 37.42 | 0.390 |
| KNeighborsRegressor | baseline | 22.97 | 41.57 | 0.248 |
| KNeighborsRegressor | tuned | 22.11 | 40.77 | 0.276 |
| SVR | baseline | 22.34 | 41.12 | 0.264 |
| SVR | tuned | 18.18 | 36.90 | 0.407 |
| XGBRegressor | baseline | 18.20 | 41.93 | 0.234 |
| XGBRegressor | tuned | 17.91 | 38.20 | 0.365 |
| MLPRegressor | baseline | 18.40 | 36.74 | 0.412 |
| MLPRegressor | tuned | 17.89 | 36.36 | 0.425 |

- Tuning found the linear defaults already best. It helped the tree most (MAE 24.11 to 21.02) by
  limiting leaf size so the tree stops memorising bookings.
- The three added model families (SVR, XGBoost, MLP) all land below the tuned forest on MAE, and
  K-nearest neighbours is the weakest row: averaging five, fifteen or seventy-five neighbours
  mixes bookings that are not really alike.
- SVR's number is the model fitted on 5,000 rows per fold, not on all 40,852 (section 4), and its
  best `C` sits at the top of the searched grid.
- Selected: tuned MLPRegressor (one hidden layer of 64 units, `alpha` 0.01). It has the lowest MAE
  (17.89) and also the lowest RMSE and highest R2, so the choice does not depend on the metric.
  XGBoost is 0.01 behind on MAE (17.91), so the two are effectively tied and the fixed rule is what
  decides.
- RMSE is about twice MAE: a few very high prices produce large errors.
- Residuals (`outputs/figures/regression_residuals.png`) have a median of +1.22 for the deployed
  MLP: the network is almost unbiased in the middle of the price range and can predict above the
  prices it was trained on (its largest prediction is 348.75). The forest it replaced had a median
  residual of +8.72, because a tree cannot predict above the values it has seen; that bias is gone,
  and the price is a larger average error on the very expensive bookings.
- Test result (deployed model, 10,214 bookings): see section 9.

## 6. Task B: IsCanceled classification

Inputs: the same 25 columns as the regression. `ADR` is not among them: `split.py` keeps it only as
the regression target. Target: `IsCanceled`.

| Model | Search space | Tried |
|---|---|---|
| LogisticRegression | `C`, `class_weight` | 12 of 12 |
| DecisionTreeClassifier | `max_depth`, `min_samples_leaf`, `min_samples_split`, `criterion`, `class_weight` | 25 of 288 |
| RandomForestClassifier | `n_estimators`, `max_depth`, `min_samples_leaf`, `max_features`, `class_weight` | 12 of 240 |
| GaussianNB | `var_smoothing` | 5 of 5 |
| KNeighborsClassifier | `n_neighbors`, `weights`, `p` | 6 of 16 |
| SVC (RBF kernel, 5,000-row fit sample) | `C`, `gamma`, `class_weight` | 5 of 24 |
| XGBClassifier | `n_estimators`, `max_depth`, `learning_rate`, `subsample`, `min_child_weight` | 10 of 108 |
| MLPClassifier | `hidden_layer_sizes`, `alpha`, `learning_rate_init` | 6 of 24 |

| Model | Stage | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC |
|---|---|---|---|---|---|---|---|
| LogisticRegression | baseline | 0.7236 | 0.5614 | 0.4494 | 0.4992 | 0.7467 | 0.5748 |
| LogisticRegression | tuned | 0.6798 | 0.4845 | 0.6936 | 0.5705 | 0.7537 | 0.5680 |
| DecisionTreeClassifier | baseline | 0.6689 | 0.4663 | 0.5536 | 0.5062 | 0.6367 | 0.3953 |
| DecisionTreeClassifier | tuned | 0.6796 | 0.4842 | 0.6948 | 0.5707 | 0.7564 | 0.5838 |
| RandomForestClassifier | baseline | 0.7560 | 0.6287 | 0.4987 | 0.5562 | 0.7862 | 0.6065 |
| RandomForestClassifier | tuned | 0.7315 | 0.5525 | 0.6537 | 0.5989 | 0.7845 | 0.6144 |
| GaussianNB | baseline | 0.6089 | 0.4156 | 0.6791 | 0.5156 | 0.6661 | 0.4353 |
| GaussianNB | tuned | 0.6089 | 0.4156 | 0.6791 | 0.5156 | 0.6661 | 0.4353 |
| KNeighborsClassifier | baseline | 0.6967 | 0.5050 | 0.5338 | 0.5190 | 0.7059 | 0.4823 |
| KNeighborsClassifier | tuned | 0.7247 | 0.5580 | 0.4908 | 0.5223 | 0.7387 | 0.5498 |
| SVC | baseline | 0.7349 | 0.5891 | 0.4476 | 0.5087 | 0.7441 | 0.5648 |
| SVC | tuned | 0.6806 | 0.4853 | 0.6895 | 0.5697 | 0.7368 | 0.5396 |
| XGBClassifier | baseline | 0.7510 | 0.6046 | 0.5433 | 0.5723 | 0.7725 | 0.6057 |
| XGBClassifier | tuned | 0.7632 | 0.6356 | 0.5332 | 0.5799 | 0.7832 | 0.6246 |
| MLPClassifier | baseline | 0.7267 | 0.5571 | 0.5296 | 0.5430 | 0.7624 | 0.5739 |
| MLPClassifier | tuned | 0.7322 | 0.5628 | 0.5663 | 0.5645 | 0.7704 | 0.5955 |

- Accuracy alone is misleading: predicting "never cancels" scores 69.3% on the scored rows.
  GaussianNB (0.609) and the default decision tree (0.669) do worse than that rule.
- `class_weight="balanced"` won for every model that has the setting. It raises recall (the hotel
  wants to see cancellations before they happen) at the cost of precision and accuracy; ROC-AUC
  barely moves for the linear model, the SVC and the forest, so they mostly operate at a better
  point for F1. The tree genuinely improved (ROC-AUC 0.637 to 0.756) once `min_samples_leaf`
  stopped it memorising.
- The added models do not displace the forest. XGBoost is the closest: its untuned F1 (0.572) is
  already above the tuned logistic regression, and tuning adds 0.008. GaussianNB gains nothing from
  tuning and K-nearest neighbours almost nothing; the SVC gains 0.061 F1 by balancing the classes,
  and the MLP gains 0.022 with the strongest regularisation in its grid.
- Selected: tuned RandomForestClassifier, highest tuned F1 (0.599), 0.019 ahead of XGBoost (0.580).
  The forest also leads on ROC-AUC (0.784 against 0.783); XGBoost leads on accuracy (0.763 against
  0.732), precision (0.636 against 0.553) and PR-AUC (0.625 against 0.614). The two are close, and
  the rule fixed in `config.yaml` (highest tuned F1) is what selects the forest. Figures:
  `classification_confusion_matrix.png`, `classification_roc.png`, `classification_pr.png`.
- Test result (deployed model, threshold 0.5): see section 9.

## 7. PCA and LDA

`src/features/dimred.py` fits PCA on the preprocessed training matrix of the 25 model columns
(58 columns after one-hot encoding): 21 components keep 95.3% of the variance
(`outputs/figures/pca_explained_variance.png`). LDA has one component because the target has two
classes. `src/features/dimred_compare.py` places PCA or LDA between the preprocessor and the
tuned model inside the Pipeline and scores them on the same chronological folds:

| Model | Features | Inputs | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|---|---|
| LogisticRegression | Original | 25 | 0.6798 | 0.4845 | 0.6936 | 0.5705 | 0.7537 |
| LogisticRegression | PCA | 21 | 0.6776 | 0.4812 | 0.6613 | 0.5571 | 0.7447 |
| LogisticRegression | LDA | 1 | 0.6703 | 0.4745 | 0.7018 | 0.5662 | 0.7488 |
| RandomForest | Original | 25 | 0.7315 | 0.5525 | 0.6537 | 0.5989 | 0.7845 |
| RandomForest | PCA | 21 | 0.7352 | 0.5764 | 0.5132 | 0.5430 | 0.7476 |

With only 25 raw inputs neither model suffers from dimensionality, so compression removes
information rather than noise: PCA lowers F1 and ROC-AUC for both models and costs the forest 14
points of recall. LDA's single supervised axis keeps recall but does not beat the original space.
The deployed models use the original features. The fitted PCA and LDA pipelines are still saved as
reusable artifacts (`artifacts/pca.joblib`, `artifacts/lda.joblib`, with `artifacts/dimred_metadata.json`)
by `src/features/dimred_artifacts.py`.

## 8. Task C: clustering

Inputs: `LeadTime`, `TotalNights`, `TotalGuests`, `ADR` (clipped at its training 99th percentile,
238.07) and `MarketSegment` (one-hot). All are known at confirmation and describe how and what was
booked. `IsCanceled`, `ReservationStatus`, `ReservationStatusDate` and `AssignedRoomType` are
refused by the script, so the segments cannot be a restatement of the outcome. The night and
guest columns enter once, as their sums; arrival-date fields describe the calendar, not the
booking; guest-history columns describe the guest, not this booking; and the other categorical
columns are left out so their one-hot blocks do not outweigh the four numeric inputs. Numeric
inputs are standardised inside the Pipeline (4 numeric plus 8 one-hot columns).

Search (silhouette, with Davies-Bouldin and a rule that every cluster must hold at least 1% of the
rows, so a solution that isolates one booking cannot win):

| Algorithm | Rows | Search | Baseline | Tuned |
|---|---|---|---|---|
| K-Means | all 40,852 | k 2 to 10 | k = 5: 0.2329, DB 1.3741 | k = 2: 0.2588, DB 1.5337 |
| Agglomerative | 5,000-row sample, seed 42 | ward, complete, average x k 2 to 10 | ward k = 5: 0.1825 | ward k = 2: 0.2702 |
| Gaussian mixture | same sample | 4 covariance types x 2 to 10 components | full, 5: 0.1222, not eligible | spherical, 3: 0.2611 |

The sample is used for agglomerative clustering because the full distance matrix would be
40,852 x 40,852. Complete and average linkage reach silhouettes above 0.7 only by isolating one or
two bookings and fail the 1% rule. Because K-Means is scored on all rows and the others on the
sample, `src/clustering/kmeans_sample_check.py` also scores K-Means on the same 5,000 rows: its best
eligible setting is k = 2 at 0.2614. On identical rows the best settings are ward 0.2702, K-Means
0.2614 and GMM 0.2611, within 0.01 of each other, so no algorithm is declared the winner.

The dendrogram for the ward solution on the 5,000 sampled bookings is saved at `outputs/figures/clusters_dendrogram.png`; it is truncated to the last 30 merges and labels each leaf with the number of bookings it holds, so the split into two large branches at the top and the long stays that separate last are both readable.

Deployed segmentation: K-Means with k = 5 on all training rows. Silhouette is highest at k = 2 and
then flat, so it cannot pick k; the inertia drop is 10.7% from 4 to 5 and 9.7% from 5 to 6, and
k = 7, 8 and 9 have a cluster under 1%. Two clusters split the data in half and describe
nothing, five give interpretable segments (`outputs/clusters_profile.csv`):

| Cluster | Share | Lead time | Nights | Guests | ADR | Reading |
|---|---|---|---|---|---|---|
| 2 | 44.8% | 43 | 2.8 | 2.0 | 104 | the mass market, Online TA |
| 0 | 17.9% | 204 | 3.3 | 2.0 | 102 | far-ahead planners |
| 4 | 15.3% | 28 | 2.1 | 1.0 | 98 | last-minute solo bookings, the only visible Corporate share |
| 1 | 14.6% | 70 | 3.0 | 3.1 | 174 | high-rate larger parties |
| 3 | 7.3% | 92 | 7.9 | 2.0 | 108 | long stays |

`outputs/figures/clusters_pca.png` shows the segments on the first two principal components
(60.9% of the variance): PC1 is party size and price, PC2 is planning horizon and length of stay.
On the 10,214 held-out bookings the deployed model gives silhouette 0.2304 and Davies-Bouldin
1.3754 against 0.2329 and 1.3741 on training, and every cluster share moves by less than one point.

## 9. Model selection and final test

Selection rules are fixed in `config.yaml` before any test score exists: lowest tuned CV MAE for
regression, highest tuned CV F1 for classification. Regression adds an explicit tie-break, because
its top two tuned rows are 0.011 MAE apart and a 5-fold CV cannot separate them: rows within 0.05
MAE of the best count as tied and RMSE decides, and if RMSE were a tie as well the model that
trains deterministically at its documented settings would win.

| Task | Rule outcome |
|---|---|
| Regression | MLPRegressor and XGBRegressor are tied on MAE (17.894 and 17.905); RMSE separates them (36.357 against 38.202), so MLPRegressor is deployed |
| Classification | RandomForestClassifier has the highest tuned F1 (0.599), 0.019 ahead of XGBoost; no tie-break needed |

`src/inference/fit_artifacts.py` fits the selected pipelines on all 40,852 training rows and saves
them with their metadata. `src/evaluation/final_test.py` scores exactly those files on the 10,214
locked test rows:

| Build | Model | Chronological CV | Shuffled CV on train | Locked test |
|---|---|---|---|---|
| Current | MLPRegressor | MAE 17.89, R2 0.425 | MAE 13.82, R2 0.519 | MAE 13.97, RMSE 20.12, R2 0.744 |
| Previous | RandomForestRegressor | MAE 18.62, R2 0.390 | MAE 10.69, R2 0.542 | MAE 10.63, RMSE 22.10, R2 0.691 |
| Current | RandomForestClassifier | F1 0.599, ROC-AUC 0.784 | F1 0.676, ROC-AUC 0.858 | F1 0.680, ROC-AUC 0.865 |

Both regression rows are kept, each labelled with the build it belongs to: the current row is
`outputs/final_test_results.csv` and the previous one is `outputs/final_test_results_rf_build.csv`.

**The test split prefers the model that cross-validation did not.** On the same 10,214 bookings the
random forest scores MAE 10.63 against the MLP's 13.97, while the MLP is better on RMSE (20.12
against 22.10) and R2 (0.744 against 0.691). The deployed model is still the MLP: the rule was
fixed before the test split was scored, the test rows were not used to choose a model, and changing
the choice now would mean selecting the model from the test set, which is the one thing the
protocol forbids.

Two things make the disagreement smaller than it looks. The shuffled CV rows show that both models
behave on the test split exactly as they do when the folds mix periods: the MLP goes from 17.89
chronological to 13.82 shuffled, and its test MAE is 13.97; the forest went from 18.62 to 10.69 and
its test MAE was 10.63. So the gap between the two models on the test split is the same gap they
show under shuffled folds, not a test-set accident, and the chronological order (the realistic
estimate for a future booking) reverses it in the forest's favour by only 0.73 MAE. The two models
also differ in what they miss: the forest has the lower average error, the MLP the lower
root-mean-square error, which is the metric that punishes the large misses.

`final_test.py` stamps its results with the artifacts' `fitted_at` and refuses to score the same
build twice, so a test number always belongs to the model the application serves.

Integrity note: the test split has now been scored three times in total, once per artifact build.
The first run scored a build fitted before the outlier caps (regression MAE 10.6207, classification
F1 0.6804) and is kept unchanged in `outputs/final_test_results_previous_build.csv`. The second
scored the capped random-forest build (MAE 10.6350, F1 0.6800) and is kept in
`outputs/final_test_results_rf_build.csv`. The third scored the current build, in which the
candidate models were added and the selection rule moved the regression artifact from the forest to
the MLP (MAE 13.9671, F1 0.6800). No model, setting, threshold or feature was chosen from any of
the three results; the classification numbers are identical across the second and third builds
because that artifact did not change.

## 10. The application

`python main.py app` starts the Streamlit interface (`src/app/app.py`). It loads the saved
pipelines once and never retrains on a prediction. Its nine pages cover every item the brief asks
for: dataset information and EDA, the leakage audit (with a button that runs it), baseline versus
tuned comparisons for all three tasks and PCA/LDA, every tuning search with its search space and
all tried settings, a booking form with five example bookings that returns the ADR, the
cancellation probability and the segment, the five segments with their profiles, the selected
models with CV and test results, and the artifacts with a guarded refit button.

The form only offers category values that the fitted encoder saw, derives nights, guests and the
family flag instead of asking for them, and clips inputs at the training caps, so a typed booking
is prepared exactly like a training row. A missing file produces a message naming the command that
creates it, so the application also opens on a fresh ZIP before the models are fitted.
`tests/test_app.py` opens every page and submits every example booking.

## 11. Command line and reproducibility

`main.py` exposes `analyze`, `train`, `tune`, `evaluate`, `compare`, `audit`, `final-test`,
`cluster`, `predict`, `fit-artifacts` and `app`; the README lists each with an example. All
dependencies are pinned in `requirements.txt`, the seed is 42, and the README gives the 26 steps
that rebuild every table and artifact from `data/H2.csv`. In the final review the whole sequence was
rerun from scratch and every committed table reproduced to the printed decimals (only timings
changed); after the candidate models were added the supervised side was rerun the same way, and the
rows for the three original models per task reproduced their earlier values, which is the check that
the new code did not disturb them. A submission ZIP, which has no fitted models, was also run from an
empty folder with `python main.py train --task all`, which fits the K-Means artifact before the
clustering profile needs it. 22 pytest tests pass with the models; without them the 7
model-dependent tests skip. `python main.py audit` passes all 8 hard checks.

## 12. Team contributions

| Member | GitHub | Main contributions |
|---|---|---|
| Youssef Amr | Eng-Youssef-Amr-Abdelrahman | regression baseline, the seven candidate models, tuning, figures and artifact; the shared results recorder `record.py`; smoke and inference tests |
| Youssef Elnaggar | Yousef-Elnaggar | classification baseline, the eight candidate models, tuning, figures and artifact; interpretation of the final test |
| Mohamed Fawzy | hsjsbsbsbbsgg | clustering (K-Means, agglomerative, GMM, comparison, profiles, PCA view, K-Means artifact); the Streamlit application and its tests; the first CLI entry point |
| Ziad | Zeyad-Ibrahem | shared metrics module, `run_search` tuning engine, `config.yaml`, CLI integration, clustering comparison table, `final_test.py`, split-gap analysis, coordination notes, README |
| Mohamed Bassam | Mohamedbassam25 | repository and data pipeline, shared preprocessor, leakage audit, PCA and LDA, supervised comparison tables, inference module and artifact fitting |

Each member's commits are in the repository history under their own GitHub account.

## 13. Limitations

- The train/test split is random, so one returning guest can appear on both sides and the test
  scores are optimistic for future bookings; the chronological CV scores are the honest estimate.
- The outlier caps are computed on the whole training split before cross-validation, so validation
  rows had a very small influence on six count columns (`ADR` is never capped).
- Deduplication keeps the first row of the 200 feature patterns that occur with both outcomes.
- Random search tried 12 to 25 settings for the larger spaces, so the best forest is the best of a
  sample, not a guaranteed optimum. Some best settings sit on the edge of their grid (for example
  `n_estimators` = 300 and the tree's `min_samples_leaf` = 50 in classification), so larger values
  were never tried.
- The cancellation probability comes from a class-balanced forest and works as a risk ranking, not
  a calibrated probability; the 0.5 threshold was not optimised.
- `ArrivalDateYear` is an input, so the models learn the price level of 2015 to 2017 and would need
  retraining for later years.
- SVR and SVC are fitted on a 5,000-row sample of each fold's training rows, not on all 40,852,
  because their kernel matrix does not fit in memory; their scores are the score of that model
  given a fifth of the rows, and a larger sample would change them.
- The MLP's optimizer had not fully converged at its 400-iteration cap on some folds. Raising the
  cap to 800 was tried on the same folds and scored worse on validation (MAE 19.14 against 18.40),
  so 400 was kept rather than raised further.

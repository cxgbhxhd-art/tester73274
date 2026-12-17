# NOTES - Regression (ADR)

Sections 1 to 6 record Milestone 1 (one untuned baseline). Sections 7 to 13 record Milestone 2 (three models, baseline and tuned). The prediction point and the column decisions in sections 1 and 2 apply to both.

## 1. Prediction point
We predict at booking confirmation; anything unknown then is excluded.

Why this point: the nightly price is agreed when the booking is confirmed, so a useful prediction can only use the booking details and the guest's history known at that moment.

## 2. Column decisions

| Column | Decision | Reason |
|---|---|---|
| ADR | target | this is what we predict, never an input; stored alone in `data/y_adr_train.csv` |
| LeadTime | in | days between booking and arrival, known at booking because the arrival date is set |
| ArrivalDateYear | in | arrival year is known at booking; kept as a simple price-level signal, see note below |
| ArrivalDateWeekNumber | in | arrival week is known at booking |
| ArrivalDateDayOfMonth | in | arrival day is known at booking |
| ArrivalMonth | in | arrival month (as a number) is known at booking and drives season prices |
| StaysInWeekendNights | in | weekend nights booked, part of the reservation |
| StaysInWeekNights | in | week nights booked, part of the reservation |
| Adults | in | number of adults on the booking |
| Children | in | number of children on the booking |
| Babies | in | number of babies on the booking |
| Meal | in | meal plan chosen, part of the booking agreement |
| MarketSegment | in | market segment (Online TA, Groups, Direct...) is known at booking |
| DistributionChannel | in | booking channel is known at booking |
| IsRepeatedGuest | in | past guest history, already known at booking |
| PreviousCancellations | in | past guest history, already known at booking |
| PreviousBookingsNotCanceled | in | past guest history, already known at booking |
| ReservedRoomType | in | room type reserved, known at booking |
| CustomerType | in | Transient / Group / Contract, known at booking |
| RequiredCarParkingSpaces | in | requested at booking |
| TotalOfSpecialRequests | in | special requests recorded at booking |
| TotalNights | in | derived from the two night columns, both known at booking |
| TotalGuests | in | derived from adults, children and babies |
| IsFamily | in | derived: children or babies on the booking |
| HasAgent | in | derived from Agent: booking came through an agent or OTA |
| CountryGroup | in | guest country grouped (top 10 + Other), known at booking |
| DaysInWaitingList | out | waiting days happen after the booking, unknown at confirmation |
| BookingChanges | out | changes happen after the booking; already removed in `features.py`, the script drops it if it ever returns |
| AssignedRoomType | out | assigned at check-in, not at booking; already removed in `features.py`, the script drops it if it ever returns |
| DepositType | not present | dropped in `features.py`: near-constant after dedupe (98.3% No Deposit) and measured no gain on ADR; not leakage for regression |
| IsCanceled | not present | classification target, kept out of `X_train.csv`; it is the booking outcome, not known at booking |
| ReservationStatus | not present | booking outcome (Canceled / Check-Out / No-Show), removed in `features.py` |
| ReservationStatusDate | not present | date the outcome was recorded, removed in `features.py` |

Note on ArrivalDateYear: the data covers only a few years, so the model can learn "this year was expensive" instead of the real price drivers. I keep it because prices rise year to year in this data and the year is known at booking, but I record that it does not generalise to years outside the data.

## 3. Baseline result
- Model: LinearRegression with default settings, inside a Pipeline with `build_preprocessor(X)`
- Inputs: 25 columns of `X_train.csv` (DaysInWaitingList dropped)
- MAE: 19.05
- RMSE: 36.44
- R2: 0.411
- Metrics: computed by `regression_metrics` from `src/evaluation/metrics.py` (shared team module)
- Method: 5-fold cross-validation (KFold, shuffle, random_state 42) on the training set only, out-of-fold predictions from `cross_val_predict`; the test set was not opened

## 4. Interpretation
1. R2 = 0.411: the model explains about 41% of the variance in the nightly price; the other 59% is not captured by a straight-line fit on these columns.
2. MAE = 19.05: on average the prediction is about 19 per night away from the real price, against a mean ADR of about 114 in training.
3. RMSE (36.44) is almost twice the MAE (19.05), so a small number of large errors pull the average up; ADR is not capped and reaches 5,400 in training, and those extreme prices are where the model misses most.
4. Biggest error sources: price does not move linearly with season, lead time or room type, the categorical columns become many one-hot columns that each get one fixed weight, and price drivers such as room availability and demand on the day are not in the data at all.

## 5. Leakage risks
Leakage here means a column enters the model that is not known at booking confirmation, so the score looks better than the model really is. First, post-booking columns: `BookingChanges`, `DaysInWaitingList` and `AssignedRoomType` are recorded after confirmation and relate to price, so all three are kept out of X (`DaysInWaitingList` is dropped in `baseline.py`, the other two are already removed in `features.py`). Second, the target itself: if `ADR` stayed in X the R2 would be 1.0 with nothing learned, so `split.py` moves it to `y_adr_train.csv` and it never appears in `X_train.csv`. Third, preprocessing: fitting the imputer and scaler on all data before splitting leaks fold information, so `build_preprocessor` sits inside the Pipeline and is fitted inside each CV fold on the training part only. Fourth, outcome columns: `IsCanceled`, `ReservationStatus` and `ReservationStatusDate` describe what happened to the booking and must never come back into X. Fifth, outlier caps: `outliers.py` computes the 99th-percentile caps on the whole training set before cross-validation, so each validation fold slightly shaped the caps on a few input columns (not on `ADR`, which is never capped); the effect is very small and it is recorded as a known limitation. Sixth, train/test overlap and guest history: the split is random, so near-duplicate rows and the same guest (`IsRepeatedGuest`, `PreviousCancellations`) can sit in both sets; this is a known limitation for Milestone 1, and the test set is not touched at all here.

## 6. How to run
python src/regression/baseline.py

## 7. Milestone 2 protocol

All Milestone 2 regression scores use the same evaluation, so every baseline and tuned score is directly comparable.

- Data: `data/X_train.csv` and `data/y_adr_train.csv` only (40,852 rows, 25 input columns after `DaysInWaitingList` is dropped). The test set was not opened.
- Folds: 5 chronological folds from the team's `src/tuning/search.py` (`TimeSeriesSplit` over booking dates, where booking date = arrival date minus `LeadTime`). Each fold trains on earlier bookings and validates on later ones.
- Scores: MAE, MSE, RMSE and R2 from the shared `regression_metrics`, computed once on all validation predictions together (38,606 rows; the earliest block is never a validation row in a time split).
- Recording: every row is written with the shared `log_result` into `outputs/results_regression.csv`, with the settings used and the total training time over the 5 folds.
- Why the folds changed from Milestone 1: shuffled folds let a model learn from bookings made after the ones it is scored on, including a guest's later bookings. Chronological folds always predict later bookings from earlier ones, which is what the hotel does in practice. They are stricter, so LinearRegression's MAE rises from 19.05 (Milestone 1, shuffled) to 22.28 (Milestone 2, chronological) with the same model.

## 8. Models and search spaces

The models are the seven listed for regression in `config.yaml`, each inside a Pipeline with the shared `build_preprocessor`. Tuning uses the team's `run_search` (`RandomizedSearchCV` on the same chronological folds, `random_state` 42), optimising `neg_mean_absolute_error`, the selection metric set in `config.yaml`.

| Model | Baseline settings | Search space | Settings tried |
|---|---|---|---|
| LinearRegression | defaults | `fit_intercept` [True, False], `positive` [True, False] | 4 (all) |
| DecisionTreeRegressor | defaults, `random_state` 42 | `max_depth` [6, 8, 10, 12, 15, 20, None], `min_samples_leaf` [1, 5, 10, 20, 50], `min_samples_split` [2, 10, 20], `max_features` [0.5, 1.0] | 25 of 210 |
| RandomForestRegressor | defaults (100 trees), `random_state` 42 | `n_estimators` [100, 200, 300], `max_depth` [10, 15, 20, None], `min_samples_leaf` [1, 2, 5], `max_features` [0.3, 0.5, "sqrt", 1.0] | 12 of 144 |
| KNeighborsRegressor | defaults (k = 5, uniform weights, Euclidean distance), `n_jobs` -1 | `n_neighbors` [5, 15, 35, 75], `weights` [uniform, distance], `p` [1, 2] | 6 of 16 |
| SVR | RBF kernel, C 1, epsilon 0.1, gamma "scale", fitted on a 5,000-row sample per fold | `C` [0.1, 1, 10, 50], `epsilon` [0.1, 0.5, 1.0], `gamma` ["scale", "auto", 0.01] | 6 of 36 |
| XGBRegressor | defaults (100 trees, learning rate 0.3, depth 6), `random_state` 42, `n_jobs` -1 | `n_estimators` [100, 200, 400], `max_depth` [3, 4, 6, 8], `learning_rate` [0.03, 0.05, 0.1], `subsample` [0.8, 1.0], `min_child_weight` [1, 5] | 10 of 144 |
| MLPRegressor | one hidden layer of 100, adam, `max_iter` 400, `random_state` 42 | `hidden_layer_sizes` [(64,), (128,), (64, 32), (128, 64)], `alpha` [1e-4, 1e-2, 1e-1], `learning_rate_init` [1e-3, 5e-3] | 6 of 24 |

Three things about this table:

- `criterion="absolute_error"` was tried for the decision tree and removed: on 40,852 rows a single search did not finish in 10 minutes, so it does not fit the team's time budget.
- SVR is fitted on a representative sample of each fold's training rows, because its RBF kernel builds an n x n matrix while it fits and all 40,852 rows would need about 13 GB. `src/tuning/sample_fit.py` draws 5,000 rows with the project seed from that fold's training rows only, and every fold still predicts all of its validation rows, so the SVR row is scored on the same 38,606 bookings as every other row. The 5,000-row figure is `sampled_fit.rows` in `config.yaml`. The sample is the reason to read the SVR score as "this model, given a fifth of the training rows": agglomerative clustering is sampled for the same reason and the clustering section says so as well.
- The four added candidates try fewer settings than the forest (6 to 10 instead of 12 to 25) because one fit of SVR, MLP or KNN costs seconds to a minute rather than a fraction of one. The best setting of each is therefore the best of a sample of its space, which is already recorded as a limitation for the forest.

Full search results, including the score of every setting tried, are in `outputs/tuning/regression_<model>.json`.

## 9. Results: baseline vs tuned

| Model | Stage | MAE | RMSE | R2 | Training time (s, 5 folds) |
|---|---|---|---|---|---|
| LinearRegression | baseline | 22.28 | 39.37 | 0.325 | 0.2 |
| LinearRegression | tuned | 22.28 | 39.37 | 0.325 | 0.7 |
| DecisionTreeRegressor | baseline | 24.11 | 43.75 | 0.167 | 0.7 |
| DecisionTreeRegressor | tuned | 21.02 | 40.24 | 0.295 | 0.7 |
| RandomForestRegressor | baseline | 19.31 | 39.60 | 0.317 | 33.5 |
| RandomForestRegressor | tuned | 18.62 | 37.42 | 0.390 | 12.9 |
| KNeighborsRegressor | baseline | 22.97 | 41.57 | 0.248 | 0.1 |
| KNeighborsRegressor | tuned | 22.11 | 40.77 | 0.276 | 0.2 |
| SVR | baseline | 22.34 | 41.12 | 0.264 | 36.4 |
| SVR | tuned | 18.18 | 36.90 | 0.407 | 86.2 |
| XGBRegressor | baseline | 18.20 | 41.93 | 0.234 | 0.9 |
| XGBRegressor | tuned | 17.91 | 38.20 | 0.365 | 2.7 |
| MLPRegressor | baseline | 18.40 | 36.74 | 0.412 | 44.6 |
| MLPRegressor | tuned | 17.89 | 36.36 | 0.425 | 30.8 |

- LinearRegression: tuning found that the default settings were already best, so the tuned row equals the baseline.
- DecisionTreeRegressor: tuning helped most (MAE 24.11 to 21.02). The default tree grows until every leaf is pure and memorises the training rows; limiting depth to 20 and requiring 10 rows per leaf stops that.
- RandomForestRegressor: best of the three original models. Tuning lowered MAE by 0.69 and raised R2 from 0.317 to 0.390, and training was faster because each split considers half the columns (`max_features` 0.5).
- KNeighborsRegressor: the weakest of the added models. Five nearest neighbours (the default) is already close to its tuned setting, and the best search setting is 15 neighbours with distance weights and Manhattan distance, which only moves MAE from 22.97 to 22.11. A neighbour vote averages prices over bookings that are not really alike, which is why it does not reach the tree and network models.
- SVR: the search moved it from 22.34 to 18.18 by raising `C` to 50 and `epsilon` to 0.5 with `gamma` = "scale". Two caveats: it is fitted on 5,000 rows per fold, not 40,852 (section 8), and its best `C` sits at the top of the grid, so a larger `C` was never tried.
- XGBRegressor: the strongest baseline (18.20) and the second-strongest tuned model (17.91). Its baseline R2 (0.234) is low for a MAE of 18.20: the default 100 trees at learning rate 0.3 predict conservatively, close to the middle of the price range, which keeps the average error small but flattens the fit. Tuning fixed the R2 (0.365) as well as the MAE.
- MLPRegressor: the lowest MAE (17.89), the lowest RMSE (36.36) and the highest R2 (0.425) of all fourteen rows. Tuning chose one hidden layer of 64 units with `alpha` = 0.01 and the default learning rate. It is also the row whose baseline was already strong (18.40), so most of its advantage comes from the model, not from the search.
- The gap at the top is very small: MLP 17.89, XGBoost 17.91. On a different machine or seed the order of those two could swap, and section 10 records that the choice is made by the fixed rule, not by a claim that one is truly better.
- The `best_score_` inside each tuning JSON is the mean of the five fold scores (for example 18.73 for the random forest), while the table scores all validation rows together. The ranking is the same in both.

Training times depend on the computer and will differ between runs.

Reproducibility: all scores use a fixed seed (42) and pinned library versions. The tuned RandomForestRegressor's scores can still differ by about 0.01 between computers (for example MAE 18.62 or 18.63, R2 0.390 or 0.389). With `max_features` 0.5, each split chooses among a random half of the columns, and tiny floating-point differences between machines can change which of two nearly equal splits is taken. The other rows reproduced to the decimals shown when this table was rebuilt. The MLP is the most sensitive of the rows to that effect, because its initial weights come from the seed and its optimizer is stochastic.

## 10. Model selection

Selected model: **MLPRegressor, tuned** (one hidden layer of 64 units, `alpha` 0.01, learning rate 1e-3, `max_iter` 400).

- Criterion, as set in `config.yaml` (`selection.metric: mae`, `direction: minimize`, then the tie-break below).
- The MAE is a tie, not a win. The two best tuned rows are MLPRegressor at MAE 17.894 and XGBRegressor at MAE 17.905, 0.011 apart. A 5-fold cross-validation cannot separate two rows that close, so the rule in `config.yaml` treats every row within 0.05 MAE of the best as tied and lets RMSE decide.
- RMSE does separate them: MLPRegressor 36.357 against XGBRegressor 38.202, 5% apart, far outside the 0.3% tolerance that would make RMSE a tie too. RMSE is the metric that punishes the large misses, which for a nightly price is the error the hotel feels.
- The third criterion (a model that trains deterministically at its documented settings) was therefore never reached. It exists so that a genuine tie on both metrics does not come down to a coin flip, and MLPRegressor is the row it would avoid: the network starts from random weights and its optimizer is the most seed-sensitive row in the table.
- What is honest to say about the MLP: it is the best row on all three regression metrics (MAE 17.894, RMSE 36.357, R2 0.425), but its advantage over XGBoost on MAE alone is inside the noise of the evaluation, and it is the more fragile model of the two. It does not converge at scikit-learn's default 200 iterations (section 8 and the limitations in `report/REPORT.md`), so its `max_iter` cap is part of its definition.
- `src/regression/train.py` fits this pipeline on all 40,852 training rows and saves it as `artifacts/regression.joblib` (scikit-learn Pipeline: shared preprocessor + model), and prints the selection line above, so the deployed artifact and this section cannot drift apart. The team commits the fitted artifacts so the app runs from a fresh clone; `python src/regression/train.py` rebuilds it.

### Final test result

The deployed model is scored on the locked test split (10,214 rows) by the team's `src/evaluation/final_test.py`; the result is in `outputs/final_test_results.csv`, together with the `fitted_at` stamp of the artifacts it scored. The row for the build that was deployed before the candidate models were added is kept beside it, so both are on the record:

| Build | Model | Test rows | MAE | RMSE | R2 |
|---|---|---|---|---|---|
| Current | MLPRegressor (tuned) | 10,214 | 13.97 | 20.12 | 0.744 |
| Previous | RandomForestRegressor (tuned) | 10,214 | 10.63 | 22.10 | 0.691 |

- **The test split prefers the model that cross-validation did not.** On the same 10,214 bookings the previous forest has the lower MAE (10.63 against 13.97), while the MLP has the lower RMSE (20.12 against 22.10) and the higher R2 (0.744 against 0.691). The deployed model stays the MLP because the selection rule was fixed before the test split was scored and the test rows were not used to choose a model; changing the choice now would be selecting from the test set.
- The disagreement is consistent with what the two models do when the folds mix periods. Shuffled 5-fold CV on the training split gives the MLP MAE 13.82 and the forest 10.69, and their test scores are 13.97 and 10.63: both models land on their shuffled level, so the test split is not treating one of them unfairly. On the chronological folds, which are the realistic estimate for a future booking, the MLP leads by 0.73 MAE.
- The two models also fail differently: the forest has the lower average error, the MLP the lower root-mean-square error, which is the metric that punishes the large misses. For a nightly price, one large miss costs more than several small ones.
- Why the earlier table changed: the first test run (MAE 10.62, RMSE 22.12, R2 0.690) scored an earlier build of `artifacts/regression.joblib` fitted on the training rows before the outlier caps. The second (MAE 10.63) scored the capped random-forest build. The third scored the current build, in which the candidate models were added and the selection rule moved the artifact from the forest to the MLP. No model, setting or threshold was chosen from any test score.
- The test RMSE is lower than the shuffled cross-validation RMSE because the most extreme prices, up to 5,400, fall in the training split.
- For future bookings, the chronological MAE (17.89) is the more realistic estimate; the test MAE (13.97) measures accuracy on bookings from the same period as the training data.

## 11. Figures

Both figures use the selected model's chronological validation predictions, training set only.

- `outputs/figures/regression_predicted_vs_actual.png`: points follow the diagonal, so the model has learned the main price pattern; the spread around the line is the MAE of 17.89. The 306 bookings above an ADR of 253 are outside the view and the figure says so.
- `outputs/figures/regression_residuals.png`: the median residual (actual minus predicted) is +1.22, so the network is almost unbiased in the middle of the price range, and 52% of the bookings are under-predicted. That is a different error pattern from the forest it replaced, whose median residual was +8.72: a tree cannot predict above the values it has seen, while the network can, and its largest prediction (348.75) goes past the highest price in its training rows. The price of that reach is a larger average error on the very expensive bookings.

## 12. Milestone 2 leakage update

- Fixed: inside cross-validation, a model is never trained on bookings made after the ones it is scored on. A repeat guest can still appear in both parts, but only the realistic way round: their earlier bookings (and `IsRepeatedGuest`, `PreviousCancellations`) help predict their later ones, never the reverse.
- Unchanged and still in place: `ADR` is only the target; `BookingChanges`, `DaysInWaitingList` and `AssignedRoomType` stay out; the preprocessor is fitted inside each fold; the tuning search uses training rows only, so the test set plays no part in choosing settings or the model.
- Remaining limitations, both from shared team steps used by every task: the team's shared `outliers.py` step computes the outlier caps on the whole training split before cross-validation (very small effect, `ADR` is never capped); the team's shared random train/test split in `split.py` means the final test score (MAE 10.63) is optimistic for future bookings; section 10 explains the gap.

## 13. How to run (Milestone 2)

From the repo root, after the four data scripts:

```
python src/regression/baseline.py
python src/regression/tune.py
python src/regression/plots.py
python src/regression/train.py
```

`baseline.py` and `tune.py` write `outputs/results_regression.csv` and `outputs/tuning/regression_<model>.json`; `plots.py` writes the two figures; `train.py` writes `artifacts/regression.joblib`.

## 14. Using the saved model on a new booking

- `src/inference/predict.py` loads `artifacts/regression.joblib` once and never retrains.
- A booking typed in the application or on the command line is turned into the same 25 columns the model was trained on: `TotalNights`, `TotalGuests`, `IsFamily`, `ArrivalMonth` and `ArrivalDateWeekNumber` are derived, never typed, and the inputs are then clipped at the training caps that `outliers.py` used (for example `LeadTime` at 336 days), because the model only ever saw capped values.
- The week number follows the H2 file's own rule (weeks start on Sunday, week 1 holds 1 January), not the ISO week, so 16 June 2016 is week 25 exactly as in the training rows.
- Example from `python main.py predict --task regression` with the default booking (2 adults, 3 nights, Online TA, arrival 16 June 2016): predicted ADR 114.29 per night.
- `tests/test_inference.py` checks that the week rule reproduces all 79,330 raw rows, that a typed week is replaced by the derived one, that a booking with `LeadTime` 600 is scored exactly like the same booking at the cap of 336, that `TotalNights` is built before the caps, and that every category the form offers is one the model saw in training. The tests that need the fitted models skip with a clear message when `artifacts/` is empty, as in a fresh submission ZIP.

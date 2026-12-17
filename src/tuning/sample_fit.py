"""Fit one estimator on a representative sample of the training rows.

SVR and SVC with an RBF kernel build an n x n kernel matrix while they fit, which
costs O(n^2) memory: the 40,852 training rows of this project would need about
13 GB. Agglomerative clustering in `src/clustering/hierarchical.py` samples for the
same reason, and this wrapper follows that decision for the two kernel models.

The difference from the clustering sample is deliberate and keeps the comparison
honest: only the rows the model is FITTED on are sampled. Every cross-validation
fold still predicts all of its validation rows, so an SVR or SVC row is scored on
exactly the same bookings as every other row of the same table, and the number in
the table is the model's score, not a score on a smaller question.

The sample is drawn with the project seed from each fold's training rows only
(`train_test_split`), stratified on the target for a classifier, so
- no validation row ever reaches the fit,
- a fold's sample stays inside that fold's period, and
- the search in `src/tuning/search.py` refits the same wrapper inside every fold,
  so tuning sees the same sampling as the baseline.

The wrapped estimator's settings stay reachable as `estimator__<name>`, so a search
space names them `model__estimator__C` and so on.
"""

import sys
from pathlib import Path

import numpy as np
from sklearn.base import BaseEstimator, clone
from sklearn.model_selection import train_test_split

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

# The sample size the project uses unless config.yaml says otherwise.
DEFAULT_ROWS = 5000


def configured_rows(config=None):
    """The sample size from config.yaml (`sampled_fit.rows`), with a fallback for a missing key."""
    if config is None:
        from src.tuning.search import _load_config
        config = _load_config()
    return int((config or {}).get("sampled_fit", {}).get("rows", DEFAULT_ROWS))


def _take(rows, index):
    """Rows at `index` from a DataFrame or a NumPy array, keeping the input type."""
    return rows.iloc[index] if hasattr(rows, "iloc") else rows[index]


class SampleFit(BaseEstimator):
    """A pipeline step that fits `estimator` on at most `rows` training rows.

    Use `SampledRegressor` or `SampledClassifier`, which tell scikit-learn what kind
    of estimator this is, so the scorers and the search spaces behave as they do for
    the models that are fitted on every row.
    """

    def __init__(self, estimator=None, rows=DEFAULT_ROWS, seed=42, stratify=False):
        self.estimator = estimator
        self.rows = rows
        self.seed = seed
        self.stratify = stratify

    def _sample_index(self, X, y):
        """The rows to fit on: all of them when they fit in the sample, else a seeded subset."""
        n_rows = len(X)
        if self.rows is None or n_rows <= int(self.rows):
            return None
        index = np.arange(n_rows)
        stratify = np.asarray(y) if (self.stratify and y is not None) else None
        _, kept = train_test_split(
            index,
            train_size=int(self.rows),
            random_state=self.seed,
            stratify=stratify,
        )
        return np.sort(kept)

    def fit(self, X, y=None):
        index = self._sample_index(X, y)
        X_fit = X if index is None else _take(X, index)
        y_fit = y if (index is None or y is None) else _take(y, index)
        self.estimator_ = clone(self.estimator)
        self.estimator_.fit(X_fit, y_fit)
        self.n_fit_rows_ = int(len(X_fit))
        self.n_input_rows_ = int(len(X))
        return self

    def predict(self, X):
        return self.estimator_.predict(X)

    def predict_proba(self, X):
        return self.estimator_.predict_proba(X)

    def decision_function(self, X):
        return self.estimator_.decision_function(X)

    @property
    def classes_(self):
        return self.estimator_.classes_

    def __sklearn_tags__(self):
        """Report the wrapped estimator's tags, so the scorers know it is a classifier or a regressor."""
        if self.estimator is None:
            return super().__sklearn_tags__()
        return self.estimator.__sklearn_tags__()


class SampledRegressor(SampleFit):
    """`SampleFit` for a regression estimator."""

    _estimator_type = "regressor"


class SampledClassifier(SampleFit):
    """`SampleFit` for a classification estimator."""

    _estimator_type = "classifier"

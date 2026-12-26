"""AdaBoost implementations.

Attribution:
- ``DecisionStump`` and ``Adaboost`` (Full AdaBoost, Freund & Schapire 1997)
  are kept from ``mlfromscratch/adaboost.py``: https://github.com/patrickloeber/MLfromscratch
  (Only diagnostic attributes ``round_errors_`` and ``final_weights_`` are
  recorded during ``fit()`` without changing any algorithmic behavior.)
- ``SimplifiedAdaBoost`` implements the simplified pseudocode from Princeton, Slide 24:
  https://www.cs.princeton.edu/courses/archive/spring26/cos226/lectures/99MultiplicativeWeights.pdf
"""

from __future__ import annotations

import numpy as np


# Decision stump used as weak classifier (patrickloeber/MLfromscratch, MIT)
class DecisionStump:
    def __init__(self) -> None:
        self.polarity = 1
        self.feature_idx = None
        self.threshold = None
        self.alpha = None

    def predict(self, X):
        n_samples = X.shape[0]
        X_column = X[:, self.feature_idx]
        predictions = np.ones(n_samples)
        if self.polarity == 1:
            predictions[X_column < self.threshold] = -1
        else:
            predictions[X_column > self.threshold] = -1

        return predictions


def _fit_best_stump(X, y, w):
    """Exact greedy search from patrickloeber/MLfromscratch (O(D * n^2))."""
    n_samples, n_features = X.shape
    clf = DecisionStump()
    min_error = float("inf")

    # greedy search to find best threshold and feature
    for feature_i in range(n_features):
        X_column = X[:, feature_i]
        thresholds = np.unique(X_column)

        for threshold in thresholds:
            # predict with polarity 1
            p = 1
            predictions = np.ones(n_samples)
            predictions[X_column < threshold] = -1

            # Error = sum of weights of misclassified samples
            misclassified = w[y != predictions]
            error = sum(misclassified)

            if error > 0.5:
                error = 1 - error
                p = -1

            # store the best configuration
            if error < min_error:
                clf.polarity = p
                clf.threshold = threshold
                clf.feature_idx = feature_i
                min_error = error

    return clf, min_error


class Adaboost:
    """Full AdaBoost (Freund & Schapire, 1997).

    Kept faithful to ``patrickloeber/MLfromscratch`` (MIT License).
    Expects binary labels ``y`` in ``{-1, +1}``.
    """

    def __init__(self, n_clf=5):
        self.n_clf = n_clf
        self.clfs = []
        self.round_errors_ = []
        self.final_weights_ = None

    def fit(self, X, y):
        n_samples, _ = X.shape

        # Initialize weights to 1/N
        w = np.full(n_samples, (1 / n_samples))

        self.clfs = []
        self.round_errors_ = []

        # Iterate through classifiers
        for _ in range(self.n_clf):
            clf, min_error = _fit_best_stump(X, y, w)

            # calculate alpha
            EPS = 1e-10
            clf.alpha = 0.5 * np.log((1.0 - min_error + EPS) / (min_error + EPS))

            # calculate predictions and update weights
            predictions = clf.predict(X)

            w *= np.exp(-clf.alpha * y * predictions)
            # Normalize to one
            w /= np.sum(w)

            # Save classifier
            self.clfs.append(clf)
            self.round_errors_.append(float(min_error))

        self.final_weights_ = w.copy()
        return self

    def predict(self, X):
        clf_preds = [clf.alpha * clf.predict(X) for clf in self.clfs]
        y_pred = np.sum(clf_preds, axis=0)
        y_pred = np.sign(y_pred)

        return y_pred


class SimplifiedAdaBoost:
    """Simplified AdaBoost from Princeton COS 226 (Spring 2026), Slide 24.

    Reuses the exact same greedy ``_fit_best_stump`` search as ``Adaboost``
    for fair comparison, while following Princeton's simplified update and
    voting rules:
    1. Initialize sample weights ``w[i] = 1/n``.
    2. Repeat ``T`` times:
       - train a decision stump with input weighted by ``w``
       - double the weight of misclassified points (``w[wrong] *= 2``)
       - normalize ``w`` so ``sum(w) == 1``
    3. Predict using unweighted majority vote over all ``T`` stumps
       (tie-break in favor of ``-1`` / class 0, matching Slides 5 and 12).
    """

    def __init__(self, n_clf=5):
        self.n_clf = n_clf
        self.clfs = []
        self.round_errors_ = []
        self.final_weights_ = None

    def fit(self, X, y):
        n_samples, _ = X.shape
        w = np.full(n_samples, (1 / n_samples))

        self.clfs = []
        self.round_errors_ = []

        for _ in range(self.n_clf):
            clf, min_error = _fit_best_stump(X, y, w)
            predictions = clf.predict(X)

            # Double weight of incorrectly labelled points
            w[predictions != y] *= 2.0
            # Normalize weights to prevent overflow
            w /= np.sum(w)

            self.clfs.append(clf)
            self.round_errors_.append(float(min_error))

        self.final_weights_ = w.copy()
        return self

    def predict(self, X):
        votes = np.sum([clf.predict(X) for clf in self.clfs], axis=0)
        # Tie-break in favor of -1 (corresponding to label 0 in COS 226 slides)
        return np.where(votes > 0, 1.0, -1.0)

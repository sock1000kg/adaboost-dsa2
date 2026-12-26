"""Unit tests for DecisionStump, Adaboost, SimplifiedAdaBoost, and metrics."""

from __future__ import annotations

import numpy as np

from src.adaboost import Adaboost, DecisionStump, SimplifiedAdaBoost
from src.metrics import classification_metrics, stratified_train_test_split
from src.run_experiment import DATASET_SPECS, load_dataset

_SPECS_BY_KEY = {spec.key: spec for spec in DATASET_SPECS}


def test_decision_stump_upstream_polarities() -> None:
    X = np.array([[1.0], [2.4], [2.5], [4.0]])

    s1 = DecisionStump()
    s1.feature_idx, s1.threshold, s1.polarity = 0, 2.5, 1
    assert np.array_equal(s1.predict(X), np.array([-1.0, -1.0, 1.0, 1.0]))

    # Faithful to patrickloeber/MLfromscratch: strict '>' when polarity == -1
    s2 = DecisionStump()
    s2.feature_idx, s2.threshold, s2.polarity = 0, 2.5, -1
    assert np.array_equal(s2.predict(X), np.array([1.0, 1.0, 1.0, -1.0]))


def test_full_and_simplified_toy_data_and_weight_normalization() -> None:
    X = np.array(
        [
            [0.0, 0.0],
            [0.5, 1.0],
            [1.0, 0.5],
            [4.0, 4.0],
            [4.5, 3.5],
            [5.0, 5.0],
        ]
    )
    y = np.array([-1.0, -1.0, -1.0, 1.0, 1.0, 1.0])

    for cls in (Adaboost, SimplifiedAdaBoost):
        model = cls(n_clf=5).fit(X, y)
        preds = model.predict(X)
        assert np.array_equal(preds, y)
        assert model.final_weights_ is not None
        assert np.isclose(np.sum(model.final_weights_), 1.0)
        assert len(model.clfs) == 5


def test_stratified_split_preserves_ratio() -> None:
    X = np.arange(100, dtype=np.float64).reshape(50, 2)
    y = np.array([1] * 20 + [-1] * 30)
    X_train, X_test, y_train, y_test = stratified_train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    assert len(X_train) == 40
    assert len(X_test) == 10
    assert np.sum(y_test == 1) == 4
    assert np.sum(y_test == -1) == 6


def test_classification_metrics_values() -> None:
    y_true = np.array([1, 1, 1, -1, -1, -1])
    y_pred = np.array([1, 1, -1, -1, -1, 1])
    m = classification_metrics(y_true, y_pred, positive_label=1)
    assert m["tp"] == 2
    assert m["fn"] == 1
    assert m["tn"] == 2
    assert m["fp"] == 1
    assert np.isclose(m["accuracy"], 4 / 6)
    assert np.isclose(m["precision"], 2 / 3)
    assert np.isclose(m["recall"], 2 / 3)
    assert np.isclose(m["f1"], 2 / 3)


def test_breast_cancer_accuracy_above_90_percent() -> None:
    X, y, _ = load_dataset(_SPECS_BY_KEY["breast_cancer"])
    X_train, X_test, y_train, y_test = stratified_train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    full = Adaboost(n_clf=10).fit(X_train, y_train)
    simp = SimplifiedAdaBoost(n_clf=10).fit(X_train, y_train)

    assert classification_metrics(y_test, full.predict(X_test))["accuracy"] >= 0.90
    assert classification_metrics(y_test, simp.predict(X_test))["accuracy"] >= 0.90


def test_spambase_accuracy() -> None:
    X, y, _ = load_dataset(_SPECS_BY_KEY["spambase"])
    X_train, X_test, y_train, y_test = stratified_train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    full = Adaboost(n_clf=10).fit(X_train, y_train)
    simp = SimplifiedAdaBoost(n_clf=10).fit(X_train, y_train)

    assert classification_metrics(y_test, full.predict(X_test))["accuracy"] >= 0.89
    assert classification_metrics(y_test, simp.predict(X_test))["accuracy"] >= 0.89

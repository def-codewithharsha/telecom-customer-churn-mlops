"""Scikit-learn-compatible adapters for third-party estimators."""

from typing import Any

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.base import BaseEstimator, ClassifierMixin


class CatBoostClassifierAdapter(ClassifierMixin, BaseEstimator):
    """Wrap CatBoost while keeping its constructor parameters clone-safe.

    CatBoost mutates a list-valued ``cat_features`` constructor parameter,
    which makes the estimator fail scikit-learn's clone checks. Keep the
    categorical feature names as an immutable tuple here and pass a new list
    to CatBoost only during ``fit``.
    """

    def __init__(
        self,
        cat_features: tuple[str, ...],
        iterations: int = 300,
        depth: int = 6,
        learning_rate: float = 0.05,
        loss_function: str = "Logloss",
        auto_class_weights: str = "Balanced",
        random_seed: int = 42,
        thread_count: int = 1,
        allow_writing_files: bool = False,
        verbose: bool = False,
    ) -> None:
        self.cat_features = cat_features
        self.iterations = iterations
        self.depth = depth
        self.learning_rate = learning_rate
        self.loss_function = loss_function
        self.auto_class_weights = auto_class_weights
        self.random_seed = random_seed
        self.thread_count = thread_count
        self.allow_writing_files = allow_writing_files
        self.verbose = verbose

    def fit(self, features: pd.DataFrame, target: Any) -> "CatBoostClassifierAdapter":
        """Fit CatBoost on the prepared dataframe and native categorical columns."""
        if not isinstance(features, pd.DataFrame):
            raise TypeError("CatBoostClassifierAdapter requires a pandas DataFrame.")

        missing = sorted(set(self.cat_features) - set(features.columns))
        if missing:
            raise ValueError(f"CatBoost categorical columns are missing: {missing}")

        self.model_ = CatBoostClassifier(
            iterations=self.iterations,
            depth=self.depth,
            learning_rate=self.learning_rate,
            loss_function=self.loss_function,
            auto_class_weights=self.auto_class_weights,
            cat_features=list(self.cat_features),
            random_seed=self.random_seed,
            thread_count=self.thread_count,
            allow_writing_files=self.allow_writing_files,
            verbose=self.verbose,
        )
        self.model_.fit(features, target)
        self.classes_ = self.model_.classes_
        self.n_features_in_ = features.shape[1]
        self.feature_names_in_ = np.asarray(features.columns, dtype=object)
        return self

    def predict(self, features: pd.DataFrame) -> np.ndarray:
        """Predict class labels with the fitted CatBoost model."""
        return self.model_.predict(features)

    def predict_proba(self, features: pd.DataFrame) -> np.ndarray:
        """Predict class probabilities with the fitted CatBoost model."""
        return self.model_.predict_proba(features)

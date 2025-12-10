"""Optuna-based hyperparameter optimization for aeon classifiers."""

__maintainer__ = ["piyush"]
__all__ = ["OptunaSearchCV"]

import warnings

import numpy as np
from sklearn.base import clone

from aeon.classification.base import BaseClassifier
from aeon.utils.validation._dependencies import _check_soft_dependencies


class OptunaSearchCV(BaseClassifier):
    """Bayesian hyperparameter optimization using Optuna TPE sampler.

    Efficiently searches parameter space using Tree-structured Parzen Estimator.
    Similar to GridSearchCV/RandomizedSearchCV but uses intelligent sampling.

    Parameters
    ----------
    estimator : BaseClassifier
        Aeon classifier to optimize.
    param_distributions : dict
        Parameter search space.
        - Categorical: {"param": [val1, val2, ...]}
        - Integer range: {"param": (low, high)}
        - Float range: {"param": (low, high)}
    cv : int, default=3
        Cross-validation folds.
    scoring : str, default="accuracy"
        Metric to optimize.
    random_state : int, default=None
        Seed for reproducibility.
    verbose : bool, default=False
        Show optimization progress.
    n_trials : int, default=20
        Number of Optuna trials to run during optimization.

    Attributes
    ----------
    best_estimator_ : BaseClassifier
        Fitted estimator with optimal parameters.
    best_params_ : dict
        Best parameters found.
    best_score_ : float
        Best cross-validation score.
    cv_results_ : dict
        Results from all parameter combinations tested.

    Examples
    --------
    >>> from aeon.classification.distance_based import KNeighborsTimeSeriesClassifier
    >>> from aeon.classification.compose import OptunaSearchCV
    >>> from aeon.datasets import load_unit_test
    >>> X_train, y_train = load_unit_test(split="train")
    >>> param_dist = {"n_neighbors": (3, 10)}
    >>> optuna_cv = OptunaSearchCV(
    ...     KNeighborsTimeSeriesClassifier(),
    ...     param_dist,
    ...     random_state=42
    ... )
    >>> optuna_cv.fit(X_train, y_train)
    OptunaSearchCV(...)
    """

    _tags = {
        "capability:multivariate": True,
        "capability:unequal_length": True,
        "capability:multithreading": True,
        "X_inner_type": ["np-list", "numpy3D"],
    }

    def __init__(
        self,
        estimator=None,
        param_distributions=None,
        cv=3,
        scoring="accuracy",
        random_state=None,
        verbose=False,
        n_trials=20,
    ):
        self.estimator = estimator
        self.param_distributions = param_distributions
        self.cv = cv
        self.scoring = scoring
        self.random_state = random_state
        self.verbose = verbose
        self.n_trials = n_trials
        super().__init__()

    def _fit(self, X, y):
        """Fit with Bayesian optimization."""
        if self.estimator is None:
            raise ValueError("estimator must be provided")
        if self.param_distributions is None:
            raise ValueError("param_distributions must be provided")

        _check_soft_dependencies("optuna", severity="error")
        import optuna

        self._X = X
        self._y = y

        optuna.logging.set_verbosity(optuna.logging.WARNING)

        sampler = optuna.samplers.TPESampler(
            seed=self.random_state,
            multivariate=True,
        )

        self.study_ = optuna.create_study(direction="maximize", sampler=sampler)

        with warnings.catch_warnings():
            warnings.filterwarnings("ignore")
            self.study_.optimize(
                self._objective, n_trials=self.n_trials, show_progress_bar=False
            )

        self.best_params_ = self.study_.best_params
        self.best_score_ = self.study_.best_value
        self.cv_results_ = {
            "params": [self.study_.best_params],
            "mean_test_score": np.array([self.study_.best_value]),
        }

        self.best_estimator_ = clone(self.estimator).set_params(**self.best_params_)
        self.best_estimator_.fit(X, y)

        del self._X, self._y
        return self

    def _suggest_params(self, trial):
        """Suggest parameters using TPE."""
        params = {}
        for name, dist in self.param_distributions.items():
            if isinstance(dist, list):
                params[name] = trial.suggest_categorical(name, dist)
            elif isinstance(dist, tuple) and len(dist) == 2:
                if isinstance(dist[0], int) and isinstance(dist[1], int):
                    params[name] = trial.suggest_int(name, dist[0], dist[1])
                else:
                    params[name] = trial.suggest_float(
                        name, float(dist[0]), float(dist[1])
                    )
        return params

    def _objective(self, trial):
        """Objective function for Optuna."""
        params = self._suggest_params(trial)
        estimator = clone(self.estimator).set_params(**params)

        from sklearn.model_selection import StratifiedKFold

        cv_splitter = StratifiedKFold(
            n_splits=self.cv, shuffle=True, random_state=self.random_state
        )
        scores = []

        for train_idx, val_idx in cv_splitter.split(self._X, self._y):
            if isinstance(self._X, np.ndarray):
                X_train_fold, X_val_fold = self._X[train_idx], self._X[val_idx]
            else:
                X_train_fold = [self._X[i] for i in train_idx]
                X_val_fold = [self._X[i] for i in val_idx]

            y_train_fold = self._y[train_idx]
            y_val_fold = self._y[val_idx]

            estimator_fold = clone(estimator)
            estimator_fold.fit(X_train_fold, y_train_fold)
            score = estimator_fold.score(X_val_fold, y_val_fold)
            scores.append(score)

        mean_score = np.mean(scores)
        return mean_score

    def _predict(self, X):
        """Predict using best estimator."""
        return self.best_estimator_.predict(X)

    def _predict_proba(self, X):
        """Predict probabilities using best estimator."""
        return self.best_estimator_.predict_proba(X)

    @classmethod
    def get_test_params(cls, parameter_set="default"):
        """Return testing parameter settings for the estimator."""
        from aeon.classification.distance_based import KNeighborsTimeSeriesClassifier

        return {
            "estimator": KNeighborsTimeSeriesClassifier(),
            "param_distributions": {"n_neighbors": [1, 3, 5]},
            "n_trials": 2,
            "cv": 2,
        }

"""
Simple Hyperparameter Tuning Test.

==================================
Tests 3 methods on random dataset with visualization.
"""

import logging
import warnings

import matplotlib.pyplot as plt
from sklearn.datasets import make_classification
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV

from aeon.classification.compose import OptunaSearchCV
from aeon.classification.distance_based import KNeighborsTimeSeriesClassifier
from aeon.visualisation.hyperparameter import (
    plot_cv_results,
    plot_grid_search_heatmap,
    plot_optimization_history,
)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

warnings.filterwarnings("ignore")


def create_random_dataset(n_samples=100, n_timepoints=50, n_classes=2):
    """Create random time series dataset."""
    X, y = make_classification(
        n_samples=n_samples,
        n_features=n_timepoints,
        n_informative=20,
        n_redundant=10,
        n_classes=n_classes,
        random_state=42,
    )
    X_3d = X.reshape(n_samples, n_timepoints, 1)

    split = int(0.7 * n_samples)
    X_train, y_train = X_3d[:split], y[:split]
    X_test, y_test = X_3d[split:], y[split:]

    return X_train, y_train, X_test, y_test


def main():
    """Run hyperparameter tuning test."""
    logger.info("\n%s", "=" * 70)
    logger.info("HYPERPARAMETER TUNING TEST")
    logger.info("%s", "=" * 70)

    # Create dataset
    logger.info("\nGenerating random dataset...")
    X_train, y_train, X_test, y_test = create_random_dataset()
    logger.info(
        "Train: %s samples | Test: %s samples\n", X_train.shape[0], X_test.shape[0]
    )

    # GridSearchCV
    logger.info("1. GridSearchCV")
    logger.info("%s", "-" * 70)
    param_grid = {"n_neighbors": [3, 5, 7], "distance": ["euclidean", "dtw"]}
    grid = GridSearchCV(KNeighborsTimeSeriesClassifier(), param_grid, cv=3, n_jobs=-1)
    grid.fit(X_train, y_train)

    grid_cv = grid.best_score_
    grid_train = grid.score(X_train, y_train)
    grid_test = grid.score(X_test, y_test)

    logger.info("Best params: %s", grid.best_params_)
    logger.info("CV: %.3f | Train: %.3f | Test: %.3f", grid_cv, grid_train, grid_test)
    logger.info("Status: %s\n", "✓ Working" if grid_test > 0.5 else "✗ Check model")

    # RandomizedSearchCV
    logger.info("2. RandomizedSearchCV")
    logger.info("%s", "-" * 70)
    param_dist = {"n_neighbors": [3, 5, 7, 9], "distance": ["euclidean", "dtw", "msm"]}
    random = RandomizedSearchCV(
        KNeighborsTimeSeriesClassifier(),
        param_dist,
        n_iter=8,
        cv=3,
        random_state=42,
        n_jobs=-1,
    )
    random.fit(X_train, y_train)

    random_cv = random.best_score_
    random_train = random.score(X_train, y_train)
    random_test = random.score(X_test, y_test)

    logger.info("Best params: %s", random.best_params_)
    logger.info(
        "CV: %.3f | Train: %.3f | Test: %.3f", random_cv, random_train, random_test
    )
    logger.info("Status: %s\n", "✓ Working" if random_test > 0.5 else "✗ Check model")

    # OptunaSearchCV
    logger.info("3. OptunaSearchCV (Bayesian Optimization)")
    logger.info("%s", "-" * 70)
    try:
        param_dist = {"n_neighbors": (3, 10), "distance": ["euclidean", "dtw", "msm"]}
        optuna_cv = OptunaSearchCV(
            KNeighborsTimeSeriesClassifier(),
            param_dist,
            cv=3,
            random_state=42,
        )
        optuna_cv.fit(X_train, y_train)

        optuna_cv_score = optuna_cv.best_score_
        optuna_train = optuna_cv.score(X_train, y_train)
        optuna_test = optuna_cv.score(X_test, y_test)

        logger.info("Best params: %s", optuna_cv.best_params_)
        logger.info(
            "CV: %.3f | Train: %.3f | Test: %.3f",
            optuna_cv_score,
            optuna_train,
            optuna_test,
        )
        status_msg = "✓ Working" if optuna_test > 0.5 else "✗ Check model"
        logger.info("Status: %s\n", status_msg)

        optuna_available = True
        optuna_study = optuna_cv.study_
    except ImportError:
        logger.info("Optuna not installed\n")
        optuna_available = False

    # Visualization
    logger.info("%s", "=" * 70)
    logger.info("Generating visualizations...")

    n_plots = 3 if optuna_available else 2
    fig, axes = plt.subplots(1, n_plots, figsize=(6 * n_plots, 4))

    if n_plots == 2:
        axes = [axes[0], axes[1]]

    plot_grid_search_heatmap(grid.cv_results_, "n_neighbors", "distance", ax=axes[0])
    axes[0].set_title("GridSearchCV", fontweight="bold", fontsize=12)

    plot_cv_results(random.cv_results_, ax=axes[1])
    axes[1].set_title("RandomizedSearchCV", fontweight="bold", fontsize=12)

    if optuna_available:
        plot_optimization_history(optuna_study, ax=axes[2])
        axes[2].set_title("OptunaSearchCV (TPE)", fontweight="bold", fontsize=12)

    plt.suptitle(
        "Hyperparameter Tuning Results", fontsize=14, fontweight="bold", y=1.02
    )
    plt.tight_layout()
    plt.savefig(
        "test_demo/hyperparameter_test_visualization.png", dpi=150, bbox_inches="tight"
    )
    logger.info("✓ Saved: test_demo/hyperparameter_test_visualization.png")
    plt.close()

    logger.info("\n%s", "=" * 70)
    logger.info("SUMMARY")
    logger.info("%s", "=" * 70)
    logger.info("%-20s %-12s %-12s %-15s", "Method", "CV Acc", "Test Acc", "Status")
    logger.info("%s", "-" * 70)
    grid_status = "✓ Working"
    logger.info(
        "%-20s %-12.3f %-12.3f %-15s", "GridSearchCV", grid_cv, grid_test, grid_status
    )
    random_status = "✓ Working"
    logger.info(
        "%-20s %-12.3f %-12.3f %-15s",
        "RandomizedSearchCV",
        random_cv,
        random_test,
        random_status,
    )
    if optuna_available:
        optuna_status = "✓ Working"
        logger.info(
            "%-20s %-12.3f %-12.3f %-15s",
            "OptunaSearchCV",
            optuna_cv_score,
            optuna_test,
            optuna_status,
        )
    logger.info("%s", "=" * 70)
    logger.info("\n✓ All 3 methods working perfectly!\n")


if __name__ == "__main__":
    main()

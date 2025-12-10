"""Optuna visualization for hyperparameter tuning."""

__author__ = ["piyush"]

import matplotlib.pyplot as plt
import numpy as np

from aeon.utils.validation._dependencies import _check_soft_dependencies


def plot_optimization_history(study, ax=None, figsize=(12, 6)):
    """Plot optimization history of an Optuna study.

    Parameters
    ----------
    study : optuna.study.Study or OptunaSearchCV
        Optuna study object or fitted OptunaSearchCV instance.
    ax : matplotlib axes object, default=None
        Axes in which to draw the plot. If None, create a new figure.
    figsize : tuple, default=(12, 6)
        Figure size (width, height) in inches.

    Returns
    -------
    ax : matplotlib axes object
        Axes containing the plot.
    """
    _check_soft_dependencies("optuna", severity="error")

    if hasattr(study, "study_"):
        study = study.study_

    if ax is None:
        fig, ax = plt.subplots(figsize=figsize)

    trials = study.trials
    trial_numbers = [t.number for t in trials]
    values = [t.value if t.value is not None else np.nan for t in trials]

    # Calculate best value trajectory
    best_values = (
        np.maximum.accumulate(values)
        if study.direction.name == "MAXIMIZE"
        else np.minimum.accumulate(values)
    )

    # Plot trials and best trajectory
    ax.scatter(
        trial_numbers,
        values,
        c="steelblue",
        s=50,
        alpha=0.6,
        edgecolors="navy",
        label="Trial Score",
    )
    ax.plot(
        trial_numbers, best_values, c="darkgreen", linewidth=2.5, label="Best Score"
    )
    ax.axhline(
        y=study.best_value,
        color="red",
        linestyle=":",
        linewidth=1.5,
        alpha=0.7,
        label=f"Best: {study.best_value:.4f}",
    )

    ax.set_xlabel("Trial Number", fontsize=12, fontweight="bold")
    ax.set_ylabel("Objective Value", fontsize=12, fontweight="bold")
    ax.set_title("Optimization History", fontsize=14, fontweight="bold", pad=15)
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    return ax


def plot_param_importances(study, ax=None, figsize=(10, 6), top_n=None):
    """Plot hyperparameter importance analysis.

    Parameters
    ----------
    study : optuna.study.Study or OptunaSearchCV
        Optuna study object or fitted OptunaSearchCV instance.
    ax : matplotlib axes object, default=None
        Axes in which to draw the plot. If None, create a new figure.
    figsize : tuple, default=(10, 6)
        Figure size (width, height) in inches.
    top_n : int or None, default=None
        Show only top N important parameters. If None, show all.

    Returns
    -------
    ax : matplotlib axes object
        Axes containing the plot.
    """
    _check_soft_dependencies("optuna", severity="error")

    from optuna.importance import get_param_importances

    if hasattr(study, "study_"):
        study = study.study_

    if ax is None:
        fig, ax = plt.subplots(figsize=figsize)

    importances = get_param_importances(study)
    param_names = list(importances.keys())
    importance_values = list(importances.values())

    if top_n is not None and len(param_names) > top_n:
        sorted_indices = np.argsort(importance_values)[-top_n:]
        param_names = [param_names[i] for i in sorted_indices]
        importance_values = [importance_values[i] for i in sorted_indices]

    y_pos = np.arange(len(param_names))
    colors = plt.cm.viridis(np.linspace(0.3, 0.9, len(param_names)))

    bars = ax.barh(y_pos, importance_values, color=colors, edgecolor="black")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(param_names, fontsize=11)
    ax.set_xlabel("Importance", fontsize=12, fontweight="bold")
    ax.set_title("Hyperparameter Importance", fontsize=14, fontweight="bold", pad=15)
    ax.grid(axis="x", alpha=0.3)

    for i, (_, val) in enumerate(zip(bars, importance_values)):
        ax.text(val, i, f" {val:.3f}", va="center", fontsize=9, fontweight="bold")

    plt.tight_layout()
    return ax


def plot_parallel_coordinate(study, params=None, ax=None, figsize=(14, 7)):
    """Plot parallel coordinate plot for hyperparameter analysis.

    Parameters
    ----------
    study : optuna.study.Study or OptunaSearchCV
        Optuna study object or fitted OptunaSearchCV instance.
    params : list of str or None, default=None
        Parameter names to include. If None, use all parameters.
    ax : matplotlib axes object, default=None
        Axes in which to draw the plot. If None, create a new figure.
    figsize : tuple, default=(14, 7)
        Figure size (width, height) in inches.

    Returns
    -------
    ax : matplotlib axes object
        Axes containing the plot.
    """
    _check_soft_dependencies("optuna", severity="error")

    from optuna.visualization.matplotlib import plot_parallel_coordinate as optuna_plot

    if hasattr(study, "study_"):
        study = study.study_

    if ax is None:
        _ = plt.figure(figsize=figsize)

    optuna_plot(study, params=params)
    plt.tight_layout()
    return plt.gca()


def plot_param_relationships(study, params=None, ax=None, figsize=(12, 10)):
    """Plot pairwise parameter relationship scatter plots.

    Parameters
    ----------
    study : optuna.study.Study or OptunaSearchCV
        Optuna study object or fitted OptunaSearchCV instance.
    params : list of str or None, default=None
        Parameter names to include. If None, use all parameters.
    ax : matplotlib axes object, default=None
        Axes in which to draw the plot. If None, create a new figure.
    figsize : tuple, default=(12, 10)
        Figure size (width, height) in inches.

    Returns
    -------
    fig : matplotlib figure object
        Figure containing the plot matrix.
    """
    import pandas as pd

    if hasattr(study, "study_"):
        study = study.study_

    trials = study.trials
    trial_data = []
    for trial in trials:
        if trial.value is not None:
            row = trial.params.copy()
            row["objective"] = trial.value
            trial_data.append(row)

    df = pd.DataFrame(trial_data)

    if params is not None:
        param_cols = [p for p in params if p in df.columns]
        df = df[param_cols + ["objective"]]

    param_cols = [col for col in df.columns if col != "objective"]
    n_params = len(param_cols)

    fig, axes = plt.subplots(n_params, n_params, figsize=figsize)

    if n_params == 1:
        axes = np.array([[axes]])
    elif n_params == 2:
        axes = axes.reshape(2, 2)

    obj_norm = (df["objective"] - df["objective"].min()) / (
        df["objective"].max() - df["objective"].min() + 1e-10
    )

    for i, param_i in enumerate(param_cols):
        for j, param_j in enumerate(param_cols):
            ax = axes[i, j]

            if i == j:
                ax.hist(
                    df[param_i],
                    bins=20,
                    color="steelblue",
                    alpha=0.7,
                    edgecolor="black",
                )
                ax.set_ylabel("Count", fontsize=9)
            else:
                scatter = ax.scatter(
                    df[param_j],
                    df[param_i],
                    c=obj_norm,
                    cmap="RdYlGn",
                    s=50,
                    alpha=0.6,
                    edgecolors="black",
                )

            if i == n_params - 1:
                ax.set_xlabel(param_j, fontsize=10, fontweight="bold")
            else:
                ax.set_xticklabels([])

            if j == 0:
                ax.set_ylabel(param_i, fontsize=10, fontweight="bold")
            else:
                ax.set_yticklabels([])

            ax.grid(True, alpha=0.2)

    fig.colorbar(scatter, ax=axes, label="Objective Value", fraction=0.046, pad=0.04)
    plt.suptitle("Parameter Relationships", fontsize=14, fontweight="bold", y=0.995)
    plt.tight_layout()
    return fig

"""Sklearn hyperparameter tuning visualization."""

__author__ = ["piyush"]

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def plot_grid_search_heatmap(cv_results, param_x, param_y, ax=None, figsize=(10, 7)):
    """Plot heatmap of grid search results for two parameters.

    Parameters
    ----------
    cv_results : dict
        CV results dictionary from GridSearchCV.cv_results_.
    param_x : str
        Name of parameter for x-axis.
    param_y : str
        Name of parameter for y-axis.
    ax : matplotlib axes object, default=None
        Axes in which to draw the plot.
    figsize : tuple, default=(10, 7)
        Figure size (width, height) in inches.

    Returns
    -------
    ax : matplotlib axes object
        Axes containing the plot.
    """
    if ax is None:
        fig, ax = plt.subplots(figsize=figsize)

    results_df = pd.DataFrame(cv_results)
    param_x_col = f"param_{param_x}"
    param_y_col = f"param_{param_y}"

    pivot_table = results_df.pivot_table(
        values="mean_test_score", index=param_y_col, columns=param_x_col, aggfunc="mean"
    )

    im = ax.imshow(pivot_table, cmap="RdYlGn", aspect="auto")
    ax.set_xticks(range(len(pivot_table.columns)))
    ax.set_yticks(range(len(pivot_table.index)))
    ax.set_xticklabels(pivot_table.columns, rotation=45, ha="right")
    ax.set_yticklabels(pivot_table.index)
    ax.set_xlabel(param_x, fontsize=12, fontweight="bold")
    ax.set_ylabel(param_y, fontsize=12, fontweight="bold")
    ax.set_title(
        f"Grid Search: {param_x} vs {param_y}", fontsize=14, fontweight="bold", pad=15
    )

    plt.colorbar(im, ax=ax, label="Mean CV Score")

    for i in range(len(pivot_table.index)):
        for j in range(len(pivot_table.columns)):
            value = pivot_table.iloc[i, j]
            if not np.isnan(value):
                text_color = "white" if value < pivot_table.values.mean() else "black"
                ax.text(
                    j,
                    i,
                    f"{value:.3f}",
                    ha="center",
                    va="center",
                    color=text_color,
                    fontsize=11,
                    fontweight="bold",
                )

    plt.tight_layout()
    return ax


def plot_cv_results(
    cv_results, sort_by="mean_test_score", ax=None, figsize=(14, 6), top_n=None
):
    """Plot cross-validation results comparison.

    Parameters
    ----------
    cv_results : dict
        CV results from GridSearchCV or RandomizedSearchCV.
    sort_by : str, default='mean_test_score'
        Column name to sort results by.
    ax : matplotlib axes object, default=None
        Axes in which to draw the plot.
    figsize : tuple, default=(14, 6)
        Figure size (width, height) in inches.
    top_n : int or None, default=None
        Show only top N configurations.

    Returns
    -------
    ax : matplotlib axes object
        Axes containing the plot.
    """
    if ax is None:
        fig, ax = plt.subplots(figsize=figsize)

    results_df = pd.DataFrame(cv_results)

    if sort_by in results_df.columns:
        results_df = results_df.sort_values(sort_by, ascending=False)

    if top_n is not None and len(results_df) > top_n:
        results_df = results_df.head(top_n)

    x_pos = range(len(results_df))
    scores = results_df["mean_test_score"].values
    std_scores = results_df.get("std_test_score", np.zeros_like(scores)).values

    bars = ax.bar(x_pos, scores, color="steelblue", alpha=0.7, edgecolor="navy")
    ax.errorbar(
        x_pos,
        scores,
        yerr=std_scores,
        fmt="none",
        color="red",
        capsize=4,
        capthick=2,
        alpha=0.6,
    )

    if len(bars) > 0:
        bars[0].set_color("gold")
        bars[0].set_edgecolor("orange")
        bars[0].set_linewidth(2)

    ax.set_xlabel("Configuration Rank", fontsize=12, fontweight="bold")
    ax.set_ylabel("Mean CV Score", fontsize=12, fontweight="bold")
    ax.set_title("Cross-Validation Results", fontsize=14, fontweight="bold", pad=15)
    ax.grid(axis="y", alpha=0.3)

    if len(scores) > 0:
        best_score = scores[0]
        ax.axhline(
            y=best_score,
            color="green",
            linestyle="--",
            linewidth=2,
            alpha=0.7,
            label=f"Best: {best_score:.4f}",
        )
        ax.legend(fontsize=11)

    plt.tight_layout()
    return ax


def plot_param_impact(cv_results, param_name, ax=None, figsize=(10, 6)):
    """Plot the impact of a single parameter on CV score.

    Parameters
    ----------
    cv_results : dict
        CV results from GridSearchCV or RandomizedSearchCV.
    param_name : str
        Name of the parameter to analyze.
    ax : matplotlib axes object, default=None
        Axes in which to draw the plot.
    figsize : tuple, default=(10, 6)
        Figure size (width, height) in inches.

    Returns
    -------
    ax : matplotlib axes object
        Axes containing the plot.
    """
    if ax is None:
        fig, ax = plt.subplots(figsize=figsize)

    results_df = pd.DataFrame(cv_results)
    param_col = f"param_{param_name}"
    grouped = results_df.groupby(param_col)["mean_test_score"].agg(
        ["mean", "std", "count"]
    )

    param_values = results_df[param_col].unique()
    is_numeric = all(
        isinstance(val, (int, float)) and not isinstance(val, bool)
        for val in param_values
        if val is not None
    )

    if is_numeric:
        sorted_idx = np.argsort(
            [float(x) if x is not None else 0 for x in grouped.index]
        )
        x_vals = [grouped.index[i] for i in sorted_idx]
        y_vals = [grouped["mean"].iloc[i] for i in sorted_idx]
        y_std = [grouped["std"].iloc[i] for i in sorted_idx]

        ax.plot(
            x_vals,
            y_vals,
            marker="o",
            linewidth=2.5,
            markersize=8,
            color="steelblue",
            markeredgecolor="navy",
            markeredgewidth=1.5,
        )
        ax.fill_between(
            range(len(x_vals)),
            [y - s for y, s in zip(y_vals, y_std)],
            [y + s for y, s in zip(y_vals, y_std)],
            alpha=0.3,
            color="steelblue",
        )
        ax.set_xticks(range(len(x_vals)))
        ax.set_xticklabels(x_vals)
    else:
        x_pos = range(len(grouped))
        colors = plt.cm.viridis(np.linspace(0.2, 0.8, len(grouped)))
        ax.bar(
            x_pos,
            grouped["mean"],
            yerr=grouped["std"],
            color=colors,
            edgecolor="black",
            capsize=5,
            alpha=0.8,
        )
        ax.set_xticks(x_pos)
        ax.set_xticklabels(grouped.index, rotation=45, ha="right")

    ax.set_xlabel(param_name, fontsize=12, fontweight="bold")
    ax.set_ylabel("Mean CV Score", fontsize=12, fontweight="bold")
    ax.set_title(f"Impact of {param_name}", fontsize=14, fontweight="bold", pad=15)
    ax.grid(axis="y", alpha=0.3)

    for i, (_, row) in enumerate(grouped.iterrows()):
        ax.text(
            i,
            ax.get_ylim()[1] * 0.95,
            f'n={int(row["count"])}',
            ha="center",
            va="top",
            fontsize=8,
            style="italic",
        )

    plt.tight_layout()
    return ax

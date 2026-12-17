"""Plot helpers for feature-ablation results."""

from __future__ import annotations

import textwrap
from typing import Any, Dict, List, Optional

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes

from src.utils.plot_labels import pretty_feature_label


plt.rcParams.update({
    "font.family": "Times New Roman",
    "font.serif": ["Times New Roman"],
})


def wrap_feature_label(label: str, width: int = 28) -> str:
    """Wrap paper labels at word boundaries without splitting chemistry terms."""
    lines = textwrap.wrap(
        str(label),
        width=width,
        break_long_words=False,
        break_on_hyphens=False,
    )
    if len(lines) > 1 and len(lines[-1].split()) == 1:
        previous_words = lines[-2].split()
        if len(previous_words) > 1:
            lines[-2] = " ".join(previous_words[:-1])
            lines[-1] = f"{previous_words[-1]} {lines[-1]}"
    return "\n".join(lines)


def metric_keys_for_ablation(is_regression: bool) -> List[tuple[str, str]]:
    if is_regression:
        return [("fold_mae", "MAE")]
    return [("fold_accuracies", "Accuracy")]


def draw_ablation_line_panel(
    ax: Axes,
    steps: List[Dict[str, Any]],
    fold_key: str,
    metric_name: str,
    baseline_metrics: Optional[Dict[str, Any]] = None,
    panel_label: Optional[str] = None,
) -> None:
    """Draw one feature-ablation metric onto an existing matplotlib axes."""
    xs = []
    means = []
    stds = []
    labels = []
    for step in steps:
        fold_values = step["metrics"].get(fold_key, [])
        if not fold_values:
            continue
        xs.append(step["n_groups"])
        means.append(np.mean(fold_values))
        stds.append(np.std(fold_values))
        labels.append(step["added_group"])

    if not xs:
        return

    xs = np.array(xs)
    means = np.array(means)
    stds = np.array(stds)

    ax.plot(xs, means, "o-", color="steelblue", linewidth=3.4, markersize=10)
    ax.fill_between(xs, means - stds, means + stds, alpha=0.2, color="steelblue")

    ax.set_ylabel(metric_name, fontsize=32)
    ax.set_xticks(xs)
    ax.set_xticklabels(
        [wrap_feature_label(pretty_feature_label(lbl)) for lbl in labels],
        fontsize=27,
        rotation=45,
        ha="right",
        rotation_mode="anchor",
    )
    ax.tick_params(axis="y", labelsize=27)
    ax.grid(axis="y", alpha=0.3)

    mean_key_map = {
        "fold_rmse": "mean_fold_rmse",
        "fold_mae": "mean_fold_mae",
        "fold_r2": "mean_fold_r2",
        "fold_accuracies": "mean_fold_accuracy",
        "fold_f1_scores": "mean_fold_f1",
    }
    last_mean_key = mean_key_map.get(fold_key)
    if last_mean_key:
        baseline_val = None
        if baseline_metrics is not None:
            baseline_val = baseline_metrics.get(last_mean_key)
        if baseline_val is None and steps:
            baseline_val = steps[-1]["metrics"].get(last_mean_key)
        if baseline_val is not None:
            ax.axhline(
                y=baseline_val,
                color="red",
                linestyle="--",
                alpha=0.6,
                label=f"Full model ({baseline_val:.4f})",
            )
            legend_loc = "upper right" if fold_key == "fold_mae" else "lower right"
            ax.legend(fontsize=27, loc=legend_loc)

    if panel_label:
        ax.text(
            0.005,
            0.97,
            panel_label,
            transform=ax.transAxes,
            ha="left",
            va="top",
            fontsize=30,
            fontweight="bold",
            bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.85, "pad": 1.0},
        )


def plot_ablation_line(
    steps: List[Dict[str, Any]],
    is_regression: bool,
    output_path: str,
    experiment_name: str,
    level: str,
    baseline_metrics: Optional[Dict[str, Any]] = None,
) -> None:
    """Draw ablation line plots (mean +/- std shaded band)."""
    metric_keys = metric_keys_for_ablation(is_regression)

    n_metrics = len(metric_keys)
    fig, axes = plt.subplots(
        n_metrics, 1,
        figsize=(18, 8.8 * n_metrics),
    )
    if n_metrics == 1:
        axes = [axes]

    for ax, (fold_key, metric_name) in zip(axes, metric_keys):
        draw_ablation_line_panel(
            ax,
            steps,
            fold_key,
            metric_name,
            baseline_metrics=baseline_metrics,
        )

    plt.tight_layout()
    fig.subplots_adjust(bottom=0.36)
    fig.savefig(output_path, dpi=200)
    plt.close(fig)
    print(f"Line plot saved to: {output_path}")

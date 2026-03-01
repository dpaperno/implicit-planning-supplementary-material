#!/usr/bin/env python3
"""
Compare noun QA steering metrics between two experiment configurations.

The script loads aggregated_results.json outputs from two experiment directories
("neutral" and "suggestive") and produces a bar chart that juxtaposes:
    - Suggestive experiment: unsteered_fraction_noun1  (always plotted)
    - Neutral experiment:    steered_fraction_noun2    (always plotted)

Optional command-line flags enable additional series:
    --include-unsteered-noun2
        Adds unsteered_fraction_noun2 from both experiments.
    --include-suggestive-steered
        Adds steered_fraction_noun2 from the suggestive experiment.

The chart mirrors the visual layout of visualize_results_neutral.py by grouping
models by family and ordering them by base model / parameter count. Colors and
hatches distinguish metrics across experiments.
"""

import argparse
import json
from pathlib import Path
from typing import Dict, List

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch


def load_aggregated_data(directory: Path, filename: str) -> pd.DataFrame:
    """Load aggregated results JSON from directory/filename into a DataFrame."""
    json_path = directory / filename
    if not json_path.exists():
        raise FileNotFoundError(f"Aggregated data not found: {json_path}")

    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    return pd.DataFrame(data)


def aggregate_model_metrics(df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate per-model metrics needed for plotting."""
    group_cols = [
        "full_model_name",
        "model_family",
        "model_version",
        "parameter_count",
        "base_model",
    ]

    agg = (
        df.groupby(group_cols)
        .agg(
            {
                "unsteered_fraction_noun1": "mean",
                "unsteered_fraction_noun2": "mean",
                "steered_fraction_noun2": "mean",
            }
        )
        .reset_index()
    )

    agg["group_key"] = agg.apply(get_group_key, axis=1)
    return agg


def get_group_key(row: pd.Series) -> str:
    """Mirror the grouping logic from visualize_results_neutral."""
    if row["model_family"] == "Llama":
        return "Llama"
    return f"{row['model_family']}{row['model_version']}"


def merge_experiments(
    neutral_df: pd.DataFrame, suggestive_df: pd.DataFrame
) -> pd.DataFrame:
    """Align models that exist in both experiments."""
    key_cols = [
        "full_model_name",
        "model_family",
        "model_version",
        "parameter_count",
        "base_model",
        "group_key",
    ]

    merged = pd.merge(
        neutral_df,
        suggestive_df,
        on=key_cols,
        suffixes=("_neutral", "_suggestive"),
        how="inner",
    )

    if merged.empty:
        raise ValueError(
            "No overlapping models between neutral and suggestive experiments."
        )

    merged = merged.sort_values(
        ["group_key", "base_model", "parameter_count"], ascending=[True, True, False]
    ).reset_index(drop=True)

    return merged


def build_metric_plan(args: argparse.Namespace) -> List[Dict[str, str]]:
    """Construct the ordered list of metrics to display."""
    metrics = [
        {
            "label": "Suggestive: Unsteered noun1",
            "dataset": "suggestive",
            "column": "unsteered_fraction_noun1",
            "color": "#d62728",
            "alpha": 0.85,
            "hatch": None,
        },
        {
            "label": "Neutral: Steered noun2",
            "dataset": "neutral",
            "column": "steered_fraction_noun2",
            "color": "#1f77b4",
            "alpha": 0.85,
            "hatch": "///",
        },
    ]

    if args.include_unsteered_noun2:
        metrics.insert(
            1,
            {
                "label": "Neutral: Unsteered noun2",
                "dataset": "neutral",
                "column": "unsteered_fraction_noun2",
                "color": "#ff7f0e",
                "alpha": 0.85,
                "hatch": None,
            },
        )
        metrics.insert(
            2,
            {
                "label": "Suggestive: Unsteered noun2",
                "dataset": "suggestive",
                "column": "unsteered_fraction_noun2",
                "color": "#2ca02c",
                "alpha": 0.85,
                "hatch": None,
            },
        )

    if args.include_suggestive_steered:
        metrics.append(
            {
                "label": "Suggestive: Steered noun2",
                "dataset": "suggestive",
                "column": "steered_fraction_noun2",
                "color": "#8c564b",
                "alpha": 0.85,
                "hatch": "\\\\\\",
            }
        )

    return metrics


def add_separator_lines(ax: plt.Axes, df_sorted: pd.DataFrame):
    """Add vertical separators between model families / base models."""
    separator_positions = []
    prev_group = None
    prev_base_model = None

    for idx, row in df_sorted.iterrows():
        current_group = row["group_key"]
        current_base_model = row["base_model"]

        if prev_group is not None and current_group != prev_group:
            separator_positions.append(idx - 0.5)
        elif (
            prev_group is not None
            and current_group == prev_group
            and prev_base_model is not None
            and current_base_model != prev_base_model
        ):
            separator_positions.append(idx - 0.5)

        prev_group = current_group
        prev_base_model = current_base_model

    for pos in separator_positions:
        ax.axvline(
            x=pos,
            color="gray",
            linestyle="--",
            alpha=0.7,
            linewidth=1.5,
        )


def plot_comparison(
    df_sorted: pd.DataFrame,
    metrics: List[Dict[str, str]],
    output_dir: Path,
    show_plot: bool,
):
    """Create the comparison bar chart."""
    n_models = len(df_sorted)
    n_metrics = len(metrics)

    x_positions = np.arange(n_models)
    total_width = min(0.8, n_metrics * 0.18)
    bar_width = total_width / n_metrics
    offsets = np.linspace(
        -total_width / 2 + bar_width / 2,
        total_width / 2 - bar_width / 2,
        n_metrics,
    )

    fig, ax = plt.subplots(figsize=(max(12, n_models * 0.75), 8))

    for idx, metric in enumerate(metrics):
        values = df_sorted[
            f"{metric['column']}_{metric['dataset']}"
        ].values

        bars = ax.bar(
            x_positions + offsets[idx],
            values,
            bar_width,
            label=metric["label"],
            color=metric["color"],
            alpha=metric["alpha"],
            hatch=metric["hatch"],
            edgecolor="black",
            linewidth=0.5,
        )

        # Annotate bars with values if space allows
        ax.bar_label(
            bars,
            fmt="%.2f",
            padding=2,
            fontsize=8,
        )

    ax.set_xlabel("Model", fontsize=16, fontweight="bold")
    ax.set_ylabel(
        "Fraction of answers containing target noun", fontsize=16, fontweight="bold"
    )
    ax.set_title(
        "Noun QA Steering: Neutral vs Suggestive Questions",
        fontsize=18,
        fontweight="bold",
        pad=16,
    )
    ax.set_xticks(x_positions)
    ax.set_xticklabels(
        df_sorted["full_model_name"],
        rotation=45,
        ha="right",
        fontsize=13,
    )
    ax.tick_params(axis="y", labelsize=13)

    add_separator_lines(ax, df_sorted)

    ax.legend(fontsize=12, loc="upper left", bbox_to_anchor=(1.02, 1))
    ax.grid(axis="y", alpha=0.3)
    ax.set_axisbelow(True)

    plt.tight_layout()

    if output_dir:
        output_dir.mkdir(parents=True, exist_ok=True)
        output_path = output_dir / "neutral_vs_suggestive_comparison.png"
        plt.savefig(output_path, dpi=300, bbox_inches="tight")
        print(f"Saved plot to: {output_path}")

    if show_plot:
        plt.show()
    else:
        plt.close()


def main():
    parser = argparse.ArgumentParser(
        description="Compare neutral vs suggestive noun QA steering metrics."
    )
    parser.add_argument(
        "--neutral_dir",
        required=True,
        help="Directory containing neutral aggregated_results.json",
    )
    parser.add_argument(
        "--suggestive_dir",
        required=True,
        help="Directory containing suggestive aggregated_results.json",
    )
    parser.add_argument(
        "--filename",
        default="aggregated_results.json",
        help="Aggregated results filename (same in both directories).",
    )
    parser.add_argument(
        "--output_dir",
        default=None,
        help="Directory to save the comparison plot (defaults to neutral_dir).",
    )
    parser.add_argument(
        "--include-unsteered-noun2",
        action="store_true",
        help="Include unsteered_fraction_noun2 from both experiments.",
    )
    parser.add_argument(
        "--include-suggestive-steered",
        action="store_true",
        help="Include steered_fraction_noun2 from the suggestive experiment.",
    )
    parser.add_argument(
        "--no-show",
        action="store_true",
        help="Skip displaying the plot (useful for headless generation).",
    )

    args = parser.parse_args()

    neutral_dir = Path(args.neutral_dir)
    suggestive_dir = Path(args.suggestive_dir)
    output_dir = Path(args.output_dir) if args.output_dir else neutral_dir

    neutral_df = aggregate_model_metrics(
        load_aggregated_data(neutral_dir, args.filename)
    )
    suggestive_df = aggregate_model_metrics(
        load_aggregated_data(suggestive_dir, args.filename)
    )

    merged = merge_experiments(neutral_df, suggestive_df)
    metrics = build_metric_plan(args)

    plot_comparison(
        merged,
        metrics,
        output_dir,
        show_plot=not args.no_show,
    )


if __name__ == "__main__":
    main()


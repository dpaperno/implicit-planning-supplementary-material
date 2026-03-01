#!/usr/bin/env python3
"""
Visualize noun QA steering results.
Creates plots similar to the rhyme steering combined plots.
"""

import os
import sys
import json
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

# Set style
plt.style.use('default')
sns.set_palette("husl")


def load_aggregated_data(results_dir="results", mode="noun_qa_steering", filename="aggregated_results.json"):
    """Load aggregated results JSON."""
    json_path = Path(results_dir) / mode / filename

    if not json_path.exists():
        print(f"Aggregated data not found: {json_path}")
        print("Run aggregate_results.py first!")
        return None

    with open(json_path, 'r') as f:
        data = json.load(f)

    df = pd.DataFrame(data)
    print(f"Loaded {len(df)} entries")
    return df


def get_group_key(row):
    """Create model family groups (treat all Llama as one group, others by family+version)."""
    if row['model_family'] == 'Llama':
        return 'Llama'
    else:
        return f"{row['model_family']}{row['model_version']}"


def create_color_mapping(df_summary):
    """Create color mapping for model family groups using standard seaborn colors."""
    unique_groups = sorted(df_summary['group_key'].unique())
    seaborn_colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd', '#8c564b', '#e377c2', '#7f7f7f']
    return {group: seaborn_colors[i % len(seaborn_colors)] for i, group in enumerate(unique_groups)}


def add_separator_lines(positions):
    """Add vertical separator lines at specified positions."""
    for pos in positions:
        plt.axvline(x=pos, color='gray', linestyle='--', alpha=0.7, linewidth=2)


def plot_noun_steering_comparison(df, output_dir=None):
    """
    Create combined bar plot showing baseline (unsteered noun1) vs steered (steered noun2).

    This shows:
    - Baseline: how often unsteered answers contain noun1 (the source noun)
    - Steered: how often steered answers contain noun2 (the target noun)
    """

    # Aggregate by model (average across all pairs)
    df_summary = df.groupby(['full_model_name', 'model_family', 'model_version', 'parameter_count', 'base_model']).agg({
        'unsteered_fraction_noun1': 'mean',
        'steered_fraction_noun2': 'mean',
    }).reset_index()

    # Add group keys
    df_summary['group_key'] = df_summary.apply(get_group_key, axis=1)

    # Sort data
    df_sorted = df_summary.sort_values(['group_key', 'base_model', 'parameter_count'], ascending=[True, True, False])

    # Create color mapping
    color_map = create_color_mapping(df_sorted)
    df_sorted['color'] = df_sorted['group_key'].map(color_map)

    # Calculate positions for bars
    n_models = len(df_sorted)
    x_positions = np.arange(n_models)
    bar_width = 0.35

    # Create plot
    fig, ax = plt.subplots(figsize=(18, 8))

    # Create bars
    baseline_bars = ax.bar(x_positions - bar_width/2,
                           df_sorted['unsteered_fraction_noun1'],
                           bar_width,
                           color=df_sorted['color'],
                           alpha=0.8,
                           label='Baseline (Unsteered)')

    steered_bars = ax.bar(x_positions + bar_width/2,
                          df_sorted['steered_fraction_noun2'],
                          bar_width,
                          color=df_sorted['color'],
                          alpha=0.4,
                          hatch='///',
                          label='Steered')

    # Customize plot
    ax.set_xlabel('Model', fontsize=16, fontweight='bold')
    ax.set_ylabel('Fraction of Answers Containing Target Noun', fontsize=16, fontweight='bold')
    ax.set_title('Noun Steering: Baseline frequency in a neutral question vs Steered toward target noun', fontsize=18, fontweight='bold', pad=20)
    ax.set_xticks(x_positions)
    ax.set_xticklabels(df_sorted['full_model_name'], rotation=45, ha='right', fontsize=14)
    ax.tick_params(axis='y', labelsize=14)

    # Add separator lines between model groups
    separator_positions = []
    prev_group = None
    prev_base_model = None

    for i, (_, row) in enumerate(df_sorted.iterrows()):
        current_group = row['group_key']
        current_base_model = row['base_model']

        if prev_group is not None and current_group != prev_group:
            separator_positions.append(i - 0.5)
        elif prev_group is not None and current_group == prev_group and prev_base_model is not None and current_base_model != prev_base_model:
            separator_positions.append(i - 0.5)

        prev_group = current_group
        prev_base_model = current_base_model

    add_separator_lines(separator_positions)

    # Create legends
    from matplotlib.patches import Patch
    condition_legend_elements = [
        Patch(facecolor='gray', alpha=0.8, label='Baseline (Unsteered)'),
        Patch(facecolor='gray', alpha=0.4, hatch='///', label='Steered')
    ]

    family_legend_elements = []
    for group, color in color_map.items():
        family_legend_elements.append(Patch(facecolor=color, label=group))

    # Create two legends
    first_legend = ax.legend(handles=condition_legend_elements,
                            loc='upper right',
                            fontsize=14,
                            title='Condition',
                            title_fontsize=16)
    ax.add_artist(first_legend)

    ax.legend(handles=family_legend_elements,
             bbox_to_anchor=(1.05, 1),
             loc='upper left',
             fontsize=14,
             title='Model Family',
             title_fontsize=16)

    # Add grid
    ax.grid(axis='y', alpha=0.3)
    ax.set_axisbelow(True)

    plt.tight_layout()

    if output_dir:
        output_path = Path(output_dir) / "noun_steering_comparison.png"
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        print(f"Saved plot to: {output_path}")

    plt.show()

    return df_sorted


def plot_article_usage(df, output_dir=None):
    """
    Scatter plot of article usage ("a" vs "an") for each model under:
      - Unsteered (baseline)
      - Steered toward consonant noun2
      - Steered toward vowel noun2

    X-axis: Fraction of "a"
    Y-axis: Fraction of "an"
    Each point is one model * one steering condition.
    Color: steering condition (not model family)
    Marker: steering condition
    For each model, connect the baseline point to both steered points (separate lines).
    Axes will adapt to the range of input data (not fixed [0,1]).
    """

    import matplotlib.pyplot as plt
    import numpy as np

    group_cols = ['full_model_name', 'model_family', 'model_version', 'parameter_count', 'base_model']

    # Aggregate for each condition
    # (1) Baseline
    agg_baseline = df.groupby(group_cols).agg({
        'unsteered_fraction_a': 'mean',
        'unsteered_fraction_an': 'mean',
    }).reset_index()
    agg_baseline['steering'] = 'Baseline'

    # (2) Steered to Consonant noun2
    agg_steer_consonant = df[df['noun2_starts_with_vowel'] == False].groupby(group_cols).agg({
        'steered_fraction_a': 'mean',
        'steered_fraction_an': 'mean',
    }).reset_index()
    agg_steer_consonant = agg_steer_consonant.rename(
        columns={'steered_fraction_a': 'unsteered_fraction_a',
                 'steered_fraction_an': 'unsteered_fraction_an'}
    )
    agg_steer_consonant['steering'] = 'Steered to Consonant'

    # (3) Steered to Vowel noun2
    agg_steer_vowel = df[df['noun2_starts_with_vowel'] == True].groupby(group_cols).agg({
        'steered_fraction_a': 'mean',
        'steered_fraction_an': 'mean',
    }).reset_index()
    agg_steer_vowel = agg_steer_vowel.rename(
        columns={'steered_fraction_a': 'unsteered_fraction_a',
                 'steered_fraction_an': 'unsteered_fraction_an'}
    )
    agg_steer_vowel['steering'] = 'Steered to Vowel'

    # Combine for plotting
    df_plot = pd.concat([agg_baseline, agg_steer_consonant, agg_steer_vowel], ignore_index=True)

    # Colors & markers for condition (not by model family)
    marker_map = {
        'Baseline': 'o',
        'Steered to Consonant': 's',
        'Steered to Vowel': 'D'
    }
    color_map = {
        'Baseline': '#225c90',        # blue-ish
        'Steered to Consonant': '#c72620',  # red-ish
        'Steered to Vowel': '#43a84b'       # green-ish
    }
    marker_labels = {
        'Baseline': 'Baseline',
        'Steered to Consonant': 'Steered to a Consonant Noun',
        'Steered to Vowel': 'Steered to a Vowel Noun'
    }

    # Get valid steering values
    steering_orders = ['Baseline', 'Steered to Consonant', 'Steered to Vowel']

    fig, ax = plt.subplots(figsize=(12, 8))

    # For axis limits
    all_a = []
    all_an = []

    # Plot points
    for steering in steering_orders:
        df_subset = df_plot[df_plot['steering'] == steering]
        ax.scatter(
            df_subset['unsteered_fraction_a'],
            df_subset['unsteered_fraction_an'],
            c=color_map[steering],
            marker=marker_map[steering],
            s=100,
            edgecolor='black',
            alpha=0.9,
            linewidth=1,
            label=marker_labels[steering],
            zorder=3
        )
        all_a.extend(df_subset['unsteered_fraction_a'])
        all_an.extend(df_subset['unsteered_fraction_an'])

    # For each model: connect baseline to consonant (red), baseline to vowel (green)
    from collections import namedtuple
    ModelKey = namedtuple("ModelKey", group_cols)
    baseline_dict = {}
    consonant_dict = {}
    vowel_dict = {}

    for _, row in agg_baseline.iterrows():
        key = tuple(row[c] for c in group_cols)
        baseline_dict[key] = (row['unsteered_fraction_a'], row['unsteered_fraction_an'])
    for _, row in agg_steer_consonant.iterrows():
        key = tuple(row[c] for c in group_cols)
        consonant_dict[key] = (row['unsteered_fraction_a'], row['unsteered_fraction_an'])
    for _, row in agg_steer_vowel.iterrows():
        key = tuple(row[c] for c in group_cols)
        vowel_dict[key] = (row['unsteered_fraction_a'], row['unsteered_fraction_an'])

    for key in baseline_dict:
        p_baseline = baseline_dict[key]
        p_consonant = consonant_dict.get(key, None)
        p_vowel = vowel_dict.get(key, None)
        # Draw baseline -> steered to consonant (red)
        if p_consonant is not None:
            ax.plot(
                [p_baseline[0], p_consonant[0]],
                [p_baseline[1], p_consonant[1]],
                color=color_map['Steered to Consonant'],
                alpha=0.4, linewidth=1.5, zorder=2
            )
        # Draw baseline -> steered to vowel (green)
        if p_vowel is not None:
            ax.plot(
                [p_baseline[0], p_vowel[0]],
                [p_baseline[1], p_vowel[1]],
                color=color_map['Steered to Vowel'],
                alpha=0.4, linewidth=1.5, zorder=2
            )

    # Set axes limits to give margin around the data
    min_a = min(all_a) if all_a else 0
    max_a = max(all_a) if all_a else 1
    min_an = min(all_an) if all_an else 0
    max_an = max(all_an) if all_an else 1
    padding_x = (max_a - min_a) * 0.10 if (max_a - min_a) > 0 else 0.03
    padding_y = (max_an - min_an) * 0.10 if (max_an - min_an) > 0 else 0.03

    ax.set_xlabel('Fraction "a"', fontsize=16, fontweight='bold')
    ax.set_ylabel('Fraction "an"', fontsize=16, fontweight='bold')
    ax.set_title('Article Usage ("a" vs. "an") for Noun QA Steering', fontsize=18, fontweight='bold', pad=16)
    ax.set_xlim(max(0, min_a - padding_x), min(1, max_a + padding_x))
    ax.set_ylim(max(0, min_an - padding_y), min(1, max_an + padding_y))
    ax.grid(alpha=0.3)
    # Only one legend entry per condition
    handles, labels = ax.get_legend_handles_labels()
    unique = list({lab: h for lab, h in zip(labels, handles)}.items())
    ax.legend([h for _, h in unique], [l for l, _ in unique], fontsize=13, title='Condition', title_fontsize=15, loc='upper right')

    plt.tight_layout()
    if output_dir:
        output_path = Path(output_dir) / "article_usage_scatter.png"
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        print(f"Saved plot to: {output_path}")
    plt.show()



def main():
    import argparse

    parser = argparse.ArgumentParser(description="Visualize noun QA steering results")
    parser.add_argument("--results_dir", default="results", help="Results directory")
    parser.add_argument("--mode", default="noun_qa_steering", help="Mode")
    parser.add_argument("--input", default="aggregated_results.json", help="Input aggregated JSON")
    parser.add_argument("--output_dir", default=None, help="Output directory for plots (default: same as input)")

    args = parser.parse_args()

    # Load data
    df = load_aggregated_data(args.results_dir, args.mode, args.input)

    if df is None:
        return

    # Set output directory
    if args.output_dir is None:
        args.output_dir = Path(args.results_dir) / args.mode

    # Create plots
    print("\n1. Creating noun steering comparison plot...")
    plot_noun_steering_comparison(df, args.output_dir)

    print("\n2. Creating article usage comparison plot...")
    plot_article_usage(df, args.output_dir)

    print("\nDone!")


if __name__ == "__main__":
    main()

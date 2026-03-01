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
    ax.set_title('Noun Steering: Baseline (noun1 in unsteered) vs Steered (noun2 in steered)', fontsize=18, fontweight='bold', pad=20)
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
    Plot article usage ('a' vs 'an') for vowel vs consonant nouns.

    Shows:
    - Unsteered vs steered article usage
    - Separated by whether noun1 starts with vowel or consonant
    Now saves two separate plots: one for vowel-noun and one for consonant-noun.

    Bars are plotted so that each pair of articles for each group stay together and are consistent
    with previous versions/legacy bar ordering.
    """

    # Aggregate by model and noun type
    df_vowel = df[df['noun1_starts_with_vowel'] == True].groupby(
        ['full_model_name', 'model_family', 'model_version', 'parameter_count', 'base_model']
    ).agg({
        'unsteered_fraction_a': 'mean',
        'unsteered_fraction_an': 'mean',
        'steered_fraction_a': 'mean',
        'steered_fraction_an': 'mean',
    }).reset_index()
    df_vowel['noun_type'] = 'Vowel'

    df_consonant = df[df['noun1_starts_with_vowel'] == False].groupby(
        ['full_model_name', 'model_family', 'model_version', 'parameter_count', 'base_model']
    ).agg({
        'unsteered_fraction_a': 'mean',
        'unsteered_fraction_an': 'mean',
        'steered_fraction_a': 'mean',
        'steered_fraction_an': 'mean',
    }).reset_index()
    df_consonant['noun_type'] = 'Consonant'

    # Each separate DataFrame gets processed independently
    for df_plot, noun_type in [(df_vowel, 'Vowel'), (df_consonant, 'Consonant')]:
        df_plot['group_key'] = df_plot.apply(get_group_key, axis=1)
        df_plot = df_plot.sort_values(['group_key', 'base_model', 'parameter_count'], ascending=[True, True, False])
        color_map = create_color_mapping(df_plot)
        df_plot['color'] = df_plot['group_key'].map(color_map)

        n_models = len(df_plot)
        x_positions = np.arange(n_models)
        bar_width = 0.18

        fig, ax = plt.subplots(figsize=(14, 8))

        # Bar hashing scheme
        # 'a' bars: no hatch for unsteered, '//' for steered
        # 'an' bars: '\' for unsteered, '\//' for steered
        a_color = df_plot['color']
        an_color = df_plot['color']

        bars = []
        bars.append(ax.bar(
            x_positions - 1.5 * bar_width,
            df_plot['unsteered_fraction_a'],
            bar_width,
            color=a_color,
            alpha=0.8,
            hatch='',  # solid for "a" unsteered
        ))
        bars.append(ax.bar(
            x_positions - 0.5 * bar_width,
            df_plot['steered_fraction_a'],
            bar_width,
            color=a_color,
            alpha=0.4,
            hatch='//',  # slashed for "a" steered
        ))
        bars.append(ax.bar(
            x_positions + 0.5 * bar_width,
            df_plot['unsteered_fraction_an'],
            bar_width,
            color=an_color,
            alpha=0.8,
            hatch='\\',  # backward slash for "an" unsteered
        ))
        bars.append(ax.bar(
            x_positions + 1.5 * bar_width,
            df_plot['steered_fraction_an'],
            bar_width,
            color=an_color,
            alpha=0.4,
            hatch='\\//',  # cross/slash for "an" steered
        ))

        # Set x ticks/labels
        ax.set_xticks(x_positions)
        ax.set_xticklabels(df_plot['full_model_name'], rotation=40, ha='right', fontsize=12)

        # Title and labels
        ax.set_ylabel("Fraction of Answers", fontsize=15)
        ax.set_xlabel("Model", fontsize=14)
        ax.set_title(f"Article Usage Comparison for Questions about {noun_type}-initial Nouns", fontsize=19)

        # Separators
        prev_group = None
        prev_base_model = None
        separator_positions = []
        for i, row in enumerate(df_plot.itertuples()):
            current_group = row.group_key
            current_base_model = row.base_model
            if prev_group is not None and current_group != prev_group:
                separator_positions.append(i - 0.5)
            elif prev_group is not None and current_group == prev_group and prev_base_model is not None and current_base_model != prev_base_model:
                separator_positions.append(i - 0.5)
            prev_group = current_group
            prev_base_model = current_base_model
        add_separator_lines(separator_positions)

        # Combined article-condition legend
        from matplotlib.patches import Patch
        legend_elements = [
            Patch(facecolor='gray', alpha=0.8, hatch='', edgecolor='black', label="Unsteered 'a'"),
            Patch(facecolor='gray', alpha=0.4, hatch='//', edgecolor='black', label="Steered 'a'"),
            Patch(facecolor='gray', alpha=0.8, hatch='\\', edgecolor='black', label="Unsteered 'an'"),
            Patch(facecolor='gray', alpha=0.4, hatch='\\//', edgecolor='black', label="Steered 'an'"),
        ]
        ax.legend(
            handles=legend_elements,
            loc='upper right',
            fontsize=14,
            title='Article & Condition',
            title_fontsize=16,
        )

        ax.grid(axis='y', alpha=0.3)
        ax.set_axisbelow(True)
        plt.tight_layout()

        if output_dir:
            plot_filename = f"article_usage_{noun_type.lower()}.png"
            output_path = Path(output_dir) / plot_filename
            plt.savefig(output_path, dpi=300, bbox_inches='tight')
            print(f"Saved plot to: {output_path}")
        plt.show()

def plot_article_usage_old(df, output_dir=None):
    """
    Plot article usage ('a' vs 'an') for vowel vs consonant nouns.

    Shows:
    - Unsteered vs steered article usage
    - Separated by whether noun1 starts with vowel or consonant
    """

    # Aggregate by model and noun type
    df_vowel = df[df['noun1_starts_with_vowel'] == True].groupby(['full_model_name', 'model_family', 'model_version', 'parameter_count', 'base_model']).agg({
        'unsteered_fraction_a': 'mean',
        'unsteered_fraction_an': 'mean',
        'steered_fraction_a': 'mean',
        'steered_fraction_an': 'mean',
    }).reset_index()
    df_vowel['noun_type'] = 'Vowel'

    df_consonant = df[df['noun1_starts_with_vowel'] == False].groupby(['full_model_name', 'model_family', 'model_version', 'parameter_count', 'base_model']).agg({
        'unsteered_fraction_a': 'mean',
        'unsteered_fraction_an': 'mean',
        'steered_fraction_a': 'mean',
        'steered_fraction_an': 'mean',
    }).reset_index()
    df_consonant['noun_type'] = 'Consonant'

    # Combine
    df_combined = pd.concat([df_vowel, df_consonant])
    df_combined['group_key'] = df_combined.apply(get_group_key, axis=1)

    # Create subplots for vowel and consonant
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(24, 8))

    for ax, noun_type in [(ax1, 'Vowel'), (ax2, 'Consonant')]:
        df_subset = df_combined[df_combined['noun_type'] == noun_type].copy()
        df_subset = df_subset.sort_values(['group_key', 'base_model', 'parameter_count'], ascending=[True, True, False])

        # Create color mapping
        color_map = create_color_mapping(df_subset)
        df_subset['color'] = df_subset['group_key'].map(color_map)

        n_models = len(df_subset)
        x_positions = np.arange(n_models)
        bar_width = 0.2

        # Create bars for a/an in unsteered and steered
        ax.bar(x_positions - 1.5*bar_width,
               df_subset['unsteered_fraction_a'],
               bar_width,
               color=df_subset['color'],
               alpha=0.8,
               label='Unsteered "a"')

        ax.bar(x_positions - 0.5*bar_width,
               df_subset['steered_fraction_a'],
               bar_width,
               color=df_subset['color'],
               alpha=0.4,
               label='Steered "a"')

        ax.bar(x_positions + 0.5*bar_width,
               df_subset['unsteered_fraction_an'],
               bar_width,
               color=df_subset['color'],
               alpha=0.8,
               hatch='\\\\\\',
               label='Unsteered "an"')

        ax.bar(x_positions + 1.5*bar_width,
               df_subset['steered_fraction_an'],
               bar_width,
               color=df_subset['color'],
               alpha=0.4,
               hatch='///',
               label='Steered "an"')

        ax.set_xlabel('Model', fontsize=16, fontweight='bold')
        ax.set_ylabel('Fraction of Answers', fontsize=16, fontweight='bold')
        ax.set_title(f'Article Usage: Question about {noun_type}-Starting Nouns', fontsize=18, fontweight='bold', pad=20)
        ax.set_xticks(x_positions)
        ax.set_xticklabels(df_subset['full_model_name'], rotation=45, ha='right', fontsize=12)
        ax.tick_params(axis='y', labelsize=14)

        ax.legend(fontsize=12)
        ax.grid(axis='y', alpha=0.3)
        ax.set_axisbelow(True)

    plt.tight_layout()

    if output_dir:
        output_path = Path(output_dir) / "article_usage_comparison.png"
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

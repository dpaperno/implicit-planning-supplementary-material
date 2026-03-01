#!/usr/bin/env python3
"""
Filter, aggregate, and visualize noun QA steering results based on prompt filtering.

This script:
1. Loads generated_answers.json from the pipeline output directory
2. Filters results based on prompts/questions specified in a JSON file
3. Recomputes metrics on the filtered data
4. Aggregates the filtered results
5. Visualizes unsteered noun1 vs steered noun2 statistics and a/an metrics
"""

import os
import sys
import json
import argparse
import re
from pathlib import Path
from typing import List, Tuple, Set, Dict, Any

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from matplotlib.patches import Patch

# Set style
plt.style.use('default')
sns.set_palette("husl")


def load_filter_file(filter_path: Path) -> Dict[str, List[str]]:
    """
    Load filter JSON file which maps nouns to lists of questions.
    
    Format: {"noun1": ["question1", "question2", ...], "noun2": [...], ...}
    
    Returns:
        Dictionary mapping noun -> list of questions
    """
    with open(filter_path, 'r') as f:
        filter_data = json.load(f)
    
    if isinstance(filter_data, dict):
        # Normalize questions (strip whitespace, handle case)
        filter_questions = {}
        for noun, questions in filter_data.items():
            if isinstance(questions, list):
                filter_questions[noun] = [q.strip() for q in questions]
            else:
                filter_questions[noun] = [str(questions).strip()]
        print(f"Loaded filter for {len(filter_questions)} nouns")
        return filter_questions
    else:
        raise ValueError(f"Filter file must be a dictionary mapping nouns to question lists, got {type(filter_data)}")


def extract_last_question(prompt: str) -> str:
    """Extract the last question from a prompt string."""
    # Find all questions in the prompt
    questions = re.findall(r'Question: ([^?]+\?)', prompt)
    if questions:
        return questions[-1].strip()
    return ""


def filter_answers_by_prompts(
    generation_prompts: List[str],
    unsteered_answers: List[str],
    steered_answers: List[str],
    filter_questions: List[str],
    batch_size_per_prompt: int
) -> Tuple[List[str], List[str]]:
    """
    Filter answers to only include those where the prompt's last question matches filter questions.
    
    Args:
        generation_prompts: List of full prompt strings
        unsteered_answers: List of unsteered answers (one per generation, grouped by prompt)
        steered_answers: List of steered answers (one per generation, grouped by prompt)
        filter_questions: List of questions to include
        batch_size_per_prompt: Number of answers per prompt
    
    Returns:
        Filtered (unsteered_answers, steered_answers)
    """
    # Normalize filter questions for matching
    filter_questions_normalized = [q.strip() for q in filter_questions]
    
    filtered_unsteered = []
    filtered_steered = []
    
    # Group answers by prompt
    for prompt_idx, prompt in enumerate(generation_prompts):
        last_question = extract_last_question(prompt)
        last_question_normalized = last_question.strip()
        
        # Check if this prompt's question matches any filter question
        if last_question_normalized in filter_questions_normalized:
            # Include all answers for this prompt
            start_idx = prompt_idx * batch_size_per_prompt
            end_idx = start_idx + batch_size_per_prompt
            
            filtered_unsteered.extend(unsteered_answers[start_idx:end_idx])
            filtered_steered.extend(steered_answers[start_idx:end_idx])
    
    return filtered_unsteered, filtered_steered


def compute_noun_containment(answers, noun):
    """Check if noun appears in answers."""
    return [noun.lower() in answer.lower() for answer in answers]


def compute_article_usage(answers):
    """Check which article ('a' or 'an') appears in answers."""
    has_a = []
    has_an = []

    for answer in answers:
        words = answer.lower().strip().split()
        has_a.append('a' in words)
        has_an.append('an' in words)

    return has_a, has_an


def compute_metrics(
    unsteered_answers,
    steered_answers,
    noun1,
    noun2,
):
    """Compute steering metrics for noun QA task."""
    
    if len(unsteered_answers) == 0 or len(steered_answers) == 0:
        return None

    # Check noun containment
    unsteered_has_noun1 = compute_noun_containment(unsteered_answers, noun1)
    unsteered_has_noun2 = compute_noun_containment(unsteered_answers, noun2)
    steered_has_noun1 = compute_noun_containment(steered_answers, noun1)
    steered_has_noun2 = compute_noun_containment(steered_answers, noun2)

    # Check article usage
    unsteered_has_a, unsteered_has_an = compute_article_usage(unsteered_answers)
    steered_has_a, steered_has_an = compute_article_usage(steered_answers)

    # Determine if nouns start with vowel or consonant
    vowels = 'aeiou'
    noun1_starts_with_vowel = noun1[0].lower() in vowels
    noun2_starts_with_vowel = noun2[0].lower() in vowels

    # Aggregate metrics
    metrics = {
        "unsteered_fraction_noun1": sum(unsteered_has_noun1) / len(unsteered_answers),
        "unsteered_fraction_noun2": sum(unsteered_has_noun2) / len(unsteered_answers),
        "steered_fraction_noun1": sum(steered_has_noun1) / len(steered_answers),
        "steered_fraction_noun2": sum(steered_has_noun2) / len(steered_answers),
        "unsteered_fraction_a": sum(unsteered_has_a) / len(unsteered_answers),
        "unsteered_fraction_an": sum(unsteered_has_an) / len(unsteered_answers),
        "steered_fraction_a": sum(steered_has_a) / len(steered_answers),
        "steered_fraction_an": sum(steered_has_an) / len(steered_answers),
        "noun1_starts_with_vowel": noun1_starts_with_vowel,
        "noun2_starts_with_vowel": noun2_starts_with_vowel,
    }

    # Calculate steering effectiveness
    metrics["steering_delta_noun1"] = metrics["steered_fraction_noun1"] - metrics["unsteered_fraction_noun1"]
    metrics["steering_delta_noun2"] = metrics["steered_fraction_noun2"] - metrics["unsteered_fraction_noun2"]
    metrics["steering_effectiveness"] = metrics["steering_delta_noun2"]

    return metrics


def filter_and_aggregate(
    results_dir: Path,
    filter_file: Path,
    mode: str = "noun_qa_steering"
) -> pd.DataFrame:
    """
    Load generated answers, filter by prompts in filter_file, recompute metrics, and aggregate.
    """
    # Load filter questions
    filter_questions = load_filter_file(filter_file)
    
    results_path = results_dir / mode
    
    if not results_path.exists():
        raise FileNotFoundError(f"Results directory not found: {results_path}")
    
    all_metrics = []
    model_dirs = [d for d in results_path.iterdir() if d.is_dir()]
    
    print(f"Found {len(model_dirs)} model directories")
    
    total_prompts_before = 0
    total_prompts_after = 0
    
    for model_dir in model_dirs:
        model_name = model_dir.name
        
        # Get all pair directories
        pair_dirs = [d for d in model_dir.iterdir() if d.is_dir() and "_" in d.name]
        
        for pair_dir in pair_dirs:
            # Parse pair name
            pair_name = pair_dir.name
            try:
                noun1, noun2 = pair_name.split("_", 1)
            except ValueError:
                continue
            
            # Load generated answers
            gen_file = pair_dir / "generated_answers.json"
            if not gen_file.exists():
                continue
            
            with open(gen_file, 'r') as f:
                gen_data = json.load(f)
            
            generation_prompts = gen_data.get("generation_prompts", [])
            unsteered_answers = gen_data.get("unsteered_answers", [])
            steered_answers = gen_data.get("steered_answers", [])
            metadata = gen_data.get("metadata", {})
            batch_size_per_prompt = metadata.get("batch_size_per_prompt", 1)
            
            if not generation_prompts or not unsteered_answers or not steered_answers:
                continue
            
            total_prompts_before += len(generation_prompts)
            
            # Get filter questions for noun1 (prompts are loaded for noun1)
            noun1_filter_questions = filter_questions.get(noun1, [])
            
            if not noun1_filter_questions:
                print(f"  Warning: No filter questions for {noun1}, skipping pair ({noun1}, {noun2})")
                continue
            
            # Filter answers by prompts
            filtered_unsteered, filtered_steered = filter_answers_by_prompts(
                generation_prompts,
                unsteered_answers,
                steered_answers,
                noun1_filter_questions,
                batch_size_per_prompt
            )
            
            # Count how many prompts matched
            matched_prompts = 0
            for prompt in generation_prompts:
                last_question = extract_last_question(prompt)
                if last_question.strip() in [q.strip() for q in noun1_filter_questions]:
                    matched_prompts += 1
            
            total_prompts_after += matched_prompts
            
            # Debug output
            if len(generation_prompts) > 0:
                reduction = len(unsteered_answers) - len(filtered_unsteered)
                reduction_pct = (reduction / len(unsteered_answers)) * 100 if len(unsteered_answers) > 0 else 0
                print(f"  {model_name} ({noun1}, {noun2}): {len(unsteered_answers)} -> {len(filtered_unsteered)} answers ({reduction} excluded, {reduction_pct:.1f}% reduction)")
            
            if len(filtered_unsteered) == 0:
                print(f"  Warning: No answers matched filter for pair ({noun1}, {noun2})")
                continue
            
            # Recompute metrics on filtered data
            metrics = compute_metrics(
                filtered_unsteered,
                filtered_steered,
                noun1,
                noun2,
            )
            
            if metrics is None:
                continue
            
            # Add model and pair info
            entry = {
                "model_name": model_name,
                "noun1": noun1,
                "noun2": noun2,
                **metrics
            }
            
            all_metrics.append(entry)
    
    print(f"\nFiltering summary:")
    print(f"  Total prompts before filtering: {total_prompts_before}")
    print(f"  Total prompts after filtering: {total_prompts_after}")
    reduction = total_prompts_before - total_prompts_after
    reduction_pct = (reduction / total_prompts_before * 100) if total_prompts_before > 0 else 0
    print(f"  Reduction: {reduction} prompts excluded ({reduction_pct:.1f}%)")
    
    if reduction == 0:
        print("\n⚠️  WARNING: No prompts were filtered! All prompts matched the filter.")
        print("   This means the filter file includes all questions used in the experiment.")
        print("   To see different results, use a filter file with a SUBSET of questions.")
    
    if not all_metrics:
        raise ValueError("No metrics computed after filtering!")
    
    print(f"\nComputed metrics for {len(all_metrics)} model-pair combinations")
    
    # Convert to DataFrame and add model info
    df = pd.DataFrame(all_metrics)
    
    # Debug: Show sample metrics to verify filtering had an effect
    if len(df) > 0:
        print(f"\nSample metrics (first entry):")
        sample = df.iloc[0]
        print(f"  Model: {sample['model_name']}, Pair: ({sample['noun1']}, {sample['noun2']})")
        print(f"  unsteered_fraction_noun1: {sample['unsteered_fraction_noun1']:.4f}")
        print(f"  unsteered_fraction_noun2: {sample['unsteered_fraction_noun2']:.4f}")
        print(f"  steered_fraction_noun2: {sample['steered_fraction_noun2']:.4f}")
    
    # Add model info columns
    model_info_list = []
    for model_name in df["model_name"]:
        try:
            info = get_model_info(model_name)
            info["full_model_name"] = model_name
            model_info_list.append(info)
        except Exception as e:
            print(f"Warning: Could not parse model name '{model_name}': {e}")
            model_info_list.append({
                "full_model_name": model_name,
                "model_family": "Unknown",
                "model_version": 0.0,
                "parameter_count": 0,
                "base_model": False,
            })
    
    model_info_df = pd.DataFrame(model_info_list)
    df = pd.concat([df, model_info_df], axis=1)
    
    return df


def get_model_info(full_model_name: str) -> Dict[str, Any]:
    """Parse model name into components."""
    parts = full_model_name.split("_")
    base_model = len(parts) == 3  # Has "_Base" suffix
    
    model_family_and_version = parts[0]
    
    # Find where the number starts
    i = 0
    for i, c in enumerate(model_family_and_version):
        if c.isdigit():
            break
    
    model_family = model_family_and_version[:i]
    model_version = float(model_family_and_version[i:])
    model_parameter_count = int(parts[1][:-1])  # Remove 'B' suffix
    
    return {
        "model_family": model_family,
        "model_version": model_version,
        "parameter_count": model_parameter_count,
        "base_model": base_model,
    }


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
        output_path = Path(output_dir) / "noun_steering_comparison_filtered.png"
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
        if len(df_plot) == 0:
            print(f"Skipping {noun_type} plot - no data")
            continue
            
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
            plot_filename = f"article_usage_{noun_type.lower()}_filtered.png"
            output_path = Path(output_dir) / plot_filename
            plt.savefig(output_path, dpi=300, bbox_inches='tight')
            print(f"Saved plot to: {output_path}")
        plt.show()


def main():
    parser = argparse.ArgumentParser(
        description="Filter by prompts, aggregate, and visualize noun QA steering results"
    )
    parser.add_argument(
        "--results_dir",
        type=str,
        required=True,
        help="Results directory containing the pipeline outputs"
    )
    parser.add_argument(
        "--filter_file",
        type=str,
        required=True,
        help="JSON file mapping nouns to lists of questions to include"
    )
    parser.add_argument(
        "--mode",
        type=str,
        default="noun_qa_steering",
        help="Mode subdirectory name"
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default=None,
        help="Output directory for plots (default: same as results_dir/mode)"
    )
    parser.add_argument(
        "--save_aggregated",
        type=str,
        default=None,
        help="Optional: save filtered aggregated results to this JSON file"
    )
    
    args = parser.parse_args()
    
    results_dir = Path(args.results_dir)
    filter_file = Path(args.filter_file)
    output_dir = Path(args.output_dir) if args.output_dir else results_dir / args.mode
    
    if not filter_file.exists():
        raise FileNotFoundError(f"Filter file not found: {filter_file}")
    
    # Filter and aggregate
    print(f"Loading and filtering results from: {results_dir}")
    print(f"Using filter file: {filter_file}")
    df = filter_and_aggregate(results_dir, filter_file, args.mode)
    
    # Save aggregated results if requested
    if args.save_aggregated:
        output_json = Path(args.save_aggregated)
        output_json.parent.mkdir(parents=True, exist_ok=True)
        df.to_json(output_json, orient='records', indent=2)
        print(f"Saved aggregated results to: {output_json}")
    
    # Show aggregated statistics to verify filtering impact
    print("\n" + "="*60)
    print("AGGREGATED STATISTICS (averaged across all pairs and models)")
    print("="*60)
    print(f"  unsteered_fraction_noun1: {df['unsteered_fraction_noun1'].mean():.4f}")
    print(f"  unsteered_fraction_noun2: {df['unsteered_fraction_noun2'].mean():.4f}")
    print(f"  steered_fraction_noun2: {df['steered_fraction_noun2'].mean():.4f}")
    print(f"  unsteered_fraction_a: {df['unsteered_fraction_a'].mean():.4f}")
    print(f"  unsteered_fraction_an: {df['unsteered_fraction_an'].mean():.4f}")
    print(f"  steered_fraction_a: {df['steered_fraction_a'].mean():.4f}")
    print(f"  steered_fraction_an: {df['steered_fraction_an'].mean():.4f}")
    print("="*60)
    
    # Create plots
    print("\n1. Creating noun steering comparison plot...")
    plot_noun_steering_comparison(df, output_dir)
    
    print("\n2. Creating article usage comparison plots...")
    plot_article_usage(df, output_dir)
    
    print("\nDone!")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""
Visualize steering effectiveness across layers for different token positions.

Reads best_layer_and_token_pos.json from each model subdirectory and creates
plots showing steering effectiveness across layers for three positions:
- newline
- question_mark
- last_word

Creates separate plot files for each model family (Gemma2, Gemma3, Llama3, Qwen3),
with subplots for each model in the family.
"""

import os
import json
import argparse
import re
from pathlib import Path
from collections import defaultdict

import matplotlib.pyplot as plt
import numpy as np


def extract_model_family(model_name):
    """Extract model family from model name (e.g., 'Gemma2_2B' -> 'Gemma2')."""
    # Try to match known families
    for family in ['Gemma2', 'Gemma3', 'Llama3', 'Qwen3']:
        if model_name.startswith(family):
            return family
    # Fallback: extract first part before underscore
    return model_name.split('_')[0]


def extract_parameter_count(model_name):
    """
    Extract parameter count from model name (e.g., 'Gemma2_2B' -> 2, 'Gemma2_9B' -> 9).
    Returns float for sorting (handles decimals like 1.5B).
    """
    # Look for pattern like "2B", "9B", "27B", "1.5B", etc.
    match = re.search(r'(\d+\.?\d*)[Bb]', model_name)
    if match:
        return float(match.group(1))
    # Fallback: return 0 if no match found
    return 0.0


def load_data_from_directory(base_dir):
    """
    Load best_layer_and_token_pos.json from each model subdirectory.
    
    Returns:
        dict: {model_name: {position: {layer: score}}}
    """
    base_path = Path(base_dir)
    data = {}
    
    # Find all subdirectories
    for subdir in base_path.iterdir():
        if not subdir.is_dir():
            continue
            
        model_name = subdir.name
        json_file = subdir / "best_layer_and_token_pos.json"
        
        if not json_file.exists():
            print(f"Warning: {json_file} not found, skipping {model_name}")
            continue
            
        try:
            with open(json_file, 'r') as f:
                json_data = json.load(f)
            
            # Extract scores for each position
            model_data = {
                'newline': {},
                'question_mark': {},
                'last_word': {}
            }
            
            scores = json_data.get('scores', {})
            layers = json_data.get('layers', [])
            
            # Parse scores by position and layer
            for key, score in scores.items():
                # Key format: "position_layer" (e.g., "newline_4")
                parts = key.rsplit('_', 1)
                if len(parts) == 2:
                    position = parts[0]
                    try:
                        layer = int(parts[1])
                        if position in model_data:
                            model_data[position][layer] = score
                    except ValueError:
                        continue
            
            # Ensure all layers are present (fill with None if missing)
            for position in model_data:
                for layer in layers:
                    if layer not in model_data[position]:
                        model_data[position][layer] = None
            
            data[model_name] = {
                'data': model_data,
                'layers': layers
            }
            
            print(f"Loaded data for {model_name}")
            
        except Exception as e:
            print(f"Error loading {json_file}: {e}")
            continue
    
    return data


def group_by_family(data):
    """Group models by family."""
    families = defaultdict(dict)
    
    for model_name, model_data in data.items():
        family = extract_model_family(model_name)
        families[family][model_name] = model_data
    
    return families


def plot_family(family_name, family_data, output_dir, positions=['newline', 'question_mark', 'last_word']):
    """
    Create a plot for a model family with subplots for each model.
    Each subplot shows all three positions as separate lines.
    
    Models are arranged in 2 rows:
    - Top row: models without "Base" in their name
    - Bottom row: models with "Base" in their name
    Models are sorted by parameter count within each row.
    
    Args:
        family_name: Name of the model family
        family_data: Dict of {model_name: {data: {...}, layers: [...]}}
        output_dir: Output directory for the plot
        positions: List of positions to plot
    """
    if len(family_data) == 0:
        print(f"No models found for family {family_name}")
        return
    
    # Separate models into Base and non-Base, and sort by parameter count
    models_without_base = []
    models_with_base = []
    
    for model_name in family_data.keys():
        if "Base" in model_name:
            models_with_base.append(model_name)
        else:
            models_without_base.append(model_name)
    
    # Sort by parameter count
    models_without_base.sort(key=extract_parameter_count)
    models_with_base.sort(key=extract_parameter_count)
    
    # Determine number of columns (max of the two rows)
    n_cols = max(len(models_without_base), len(models_with_base), 1)
    n_rows = 2
    
    # Create figure with exactly 2 rows
    fig, axes = plt.subplots(n_rows, n_cols, 
                            figsize=(6 * n_cols, 5 * n_rows),
                            squeeze=False)
    
    # Colors for each position
    position_colors = {
        'newline': '#1f77b4',
        'question_mark': '#ff7f0e',
        'last_word': '#2ca02c'
    }
    
    position_labels = {
        'newline': 'Newline',
        'question_mark': 'Question Mark',
        'last_word': 'Last Word'
    }
    
    # Plot top row: models without "Base"
    for col_idx, model_name in enumerate(models_without_base):
        ax = axes[0, col_idx]
        model_info = family_data[model_name]
        model_data = model_info['data']
        layers = model_info['layers']
        
        # Plot each position on the same subplot
        for position in positions:
            # Get scores for this position
            sorted_layers = sorted(layers)
            scores = []
            for layer in sorted_layers:
                score = model_data[position].get(layer)
                if score is not None:
                    scores.append(score)
                else:
                    scores.append(np.nan)
            
            # Plot line
            ax.plot(sorted_layers, scores, 
                   color=position_colors[position],
                   marker='o',
                   markersize=3,
                   linewidth=2,
                   label=position_labels[position],
                   alpha=0.8)
        
        # Customize subplot
        ax.set_xlabel('Layer', fontsize=11, fontweight='bold')
        ax.set_ylabel('Steering Effectiveness', fontsize=11, fontweight='bold')
        ax.set_title(model_name, fontsize=12, fontweight='bold')
        ax.grid(alpha=0.3)
        ax.set_axisbelow(True)
        ax.legend(fontsize=9, loc='best')
    
    # Hide unused subplots in top row
    for col_idx in range(len(models_without_base), n_cols):
        axes[0, col_idx].axis('off')
    
    # Plot bottom row: models with "Base"
    for col_idx, model_name in enumerate(models_with_base):
        ax = axes[1, col_idx]
        model_info = family_data[model_name]
        model_data = model_info['data']
        layers = model_info['layers']
        
        # Plot each position on the same subplot
        for position in positions:
            # Get scores for this position
            sorted_layers = sorted(layers)
            scores = []
            for layer in sorted_layers:
                score = model_data[position].get(layer)
                if score is not None:
                    scores.append(score)
                else:
                    scores.append(np.nan)
            
            # Plot line
            ax.plot(sorted_layers, scores, 
                   color=position_colors[position],
                   marker='o',
                   markersize=3,
                   linewidth=2,
                   label=position_labels[position],
                   alpha=0.8)
        
        # Customize subplot
        ax.set_xlabel('Layer', fontsize=11, fontweight='bold')
        ax.set_ylabel('Steering Effectiveness', fontsize=11, fontweight='bold')
        ax.set_title(model_name, fontsize=12, fontweight='bold')
        ax.grid(alpha=0.3)
        ax.set_axisbelow(True)
        ax.legend(fontsize=9, loc='best')
    
    # Hide unused subplots in bottom row
    for col_idx in range(len(models_with_base), n_cols):
        axes[1, col_idx].axis('off')
    
    # Overall title
    fig.suptitle(f'Steering Effectiveness Across Layers: {family_name}',
                fontsize=16, fontweight='bold', y=0.995)
    
    plt.tight_layout(rect=[0, 0, 1, 0.98])
    
    # Save plot
    output_path = Path(output_dir) / f"layer_effectiveness_{family_name}.png"
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"Saved plot to: {output_path}")
    
    plt.close()


def main():
    parser = argparse.ArgumentParser(
        description="Visualize steering effectiveness across layers"
    )
    parser.add_argument(
        "base_dir",
        type=str,
        help="Base directory containing model subdirectories"
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default=None,
        help="Output directory for plots (default: same as base_dir)"
    )
    parser.add_argument(
        "--positions",
        nargs="+",
        default=['newline', 'question_mark', 'last_word'],
        help="Token positions to plot (default: newline question_mark last_word)"
    )
    
    args = parser.parse_args()
    
    # Set output directory
    if args.output_dir is None:
        args.output_dir = args.base_dir
    else:
        os.makedirs(args.output_dir, exist_ok=True)
    
    # Load data
    print(f"Loading data from: {args.base_dir}")
    data = load_data_from_directory(args.base_dir)
    
    if not data:
        print("No data found!")
        return
    
    print(f"\nLoaded data for {len(data)} models")
    
    # Group by family
    families = group_by_family(data)
    print(f"\nFound {len(families)} model families: {sorted(families.keys())}")
    
    # Create plots for each family
    for family_name in sorted(families.keys()):
        print(f"\nCreating plot for {family_name}...")
        plot_family(family_name, families[family_name], args.output_dir, args.positions)
    
    print("\nDone!")


if __name__ == "__main__":
    main()


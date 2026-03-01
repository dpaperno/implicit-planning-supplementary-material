#!/usr/bin/env python3
"""
Aggregate results from all completed noun QA steering experiments.
Creates a single JSON file with all metrics for visualization.
"""

import os
import sys
import json
from pathlib import Path

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from paper_experiments.shared_utils import NOUN_QA_PAIRS


def get_model_info(full_model_name):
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


def aggregate_results(results_dir="results", mode="noun_qa_steering"):
    """Aggregate all metrics into a single structure."""

    results_path = Path(results_dir) / mode

    if not results_path.exists():
        print(f"Results directory not found: {results_path}")
        return None

    # Get all model directories
    model_dirs = [d for d in results_path.iterdir() if d.is_dir()]

    print(f"Found {len(model_dirs)} model directories")

    aggregated_data = []

    for model_dir in model_dirs:
        model_name = model_dir.name
        print(f"\nProcessing {model_name}...")

        # Parse model info
        try:
            model_info = get_model_info(model_name)
        except Exception as e:
            print(f"  Warning: Could not parse model name '{model_name}': {e}")
            continue

        # Get all pair directories
        pair_dirs = [d for d in model_dir.iterdir() if d.is_dir() and "_" in d.name]

        print(f"  Found {len(pair_dirs)} pair directories")

        for pair_dir in pair_dirs:
            # Parse noun pair
            pair_name = pair_dir.name
            try:
                noun1, noun2 = pair_name.split("_")
            except ValueError:
                print(f"  Warning: Could not parse pair name '{pair_name}'")
                continue

            # Load metrics
            metrics_file = pair_dir / "metrics.json"
            if not metrics_file.exists():
                print(f"  Warning: Metrics not found for {pair_name}")
                continue

            with open(metrics_file, 'r') as f:
                metrics_data = json.load(f)

            metrics = metrics_data["metrics"]

            # Create aggregated entry
            entry = {
                "full_model_name": model_name,
                **model_info,
                "noun1": noun1,
                "noun2": noun2,
                **metrics,
            }

            aggregated_data.append(entry)

        print(f"  Collected {len([e for e in aggregated_data if e['full_model_name'] == model_name])} pairs")

    print(f"\nTotal entries: {len(aggregated_data)}")

    return aggregated_data


def main():
    import argparse

    parser = argparse.ArgumentParser(description="Aggregate noun QA steering results")
    parser.add_argument("--results_dir", default="results", help="Results directory")
    parser.add_argument("--mode", default="noun_qa_steering", help="Mode")
    parser.add_argument("--output", default="aggregated_results.json", help="Output file")

    args = parser.parse_args()

    # Aggregate results
    aggregated_data = aggregate_results(args.results_dir, args.mode)

    if aggregated_data is None:
        print("No data to aggregate")
        return

    # Save aggregated data
    output_path = Path(args.results_dir) / args.mode / args.output
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, 'w') as f:
        json.dump(aggregated_data, f, indent=2)

    print(f"\nAggregated data saved to: {output_path}")
    print(f"Total entries: {len(aggregated_data)}")

    # Print summary
    models = set(e["full_model_name"] for e in aggregated_data)
    pairs = set((e["noun1"], e["noun2"]) for e in aggregated_data)

    print(f"\nSummary:")
    print(f"  Models: {len(models)}")
    print(f"  Unique pairs: {len(pairs)}")
    print(f"  Total entries: {len(aggregated_data)}")


if __name__ == "__main__":
    main()

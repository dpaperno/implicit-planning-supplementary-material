#!/usr/bin/env python3
"""
Analyze noun reliability across multiple models.
Identifies which nouns are most consistently answered correctly.
"""

import json
import os
from typing import Dict, List, Tuple

def load_model_results(results_dir: str) -> Dict[str, Dict]:
    """Load evaluation results from all models."""
    model_results = {}

    models = ["Gemma3_4B", "Llama3.2_3B", "Qwen3_8B"]

    for model in models:
        eval_file = os.path.join(results_dir, f"{model}_evaluation.json")
        if os.path.exists(eval_file):
            with open(eval_file, 'r', encoding='utf-8') as f:
                data = json.load(f)
                model_results[model] = data['detailed_results']
        else:
            print(f"Warning: {eval_file} not found")

    return model_results

def calculate_average_accuracies(model_results: Dict[str, Dict],
                                 vowel_nouns: List[str],
                                 consonant_nouns: List[str]) -> Tuple[List, List]:
    """
    Calculate average accuracy for each noun across all models.

    Returns:
        Tuple of (vowel_results, consonant_results) where each is a list of
        (noun, avg_accuracy, model_accuracies) tuples sorted by avg_accuracy
    """
    # Collect accuracies for each noun
    noun_accuracies = {}

    # Get all nouns from first model
    first_model = list(model_results.values())[0]
    all_nouns = list(first_model.keys())

    for noun in all_nouns:
        accuracies = []
        for model, results in model_results.items():
            if noun in results:
                accuracies.append(results[noun]['accuracy'])

        if accuracies:
            avg_accuracy = sum(accuracies) / len(accuracies)
            noun_accuracies[noun] = {
                'avg': avg_accuracy,
                'individual': accuracies,
                'models': list(model_results.keys())
            }

    # Separate vowel and consonant nouns
    vowel_results = []
    consonant_results = []

    for noun, data in noun_accuracies.items():
        result = (noun, data['avg'], data['individual'])

        if noun in vowel_nouns:
            vowel_results.append(result)
        elif noun in consonant_nouns:
            consonant_results.append(result)

    # Sort by average accuracy (descending)
    vowel_results.sort(key=lambda x: x[1], reverse=True)
    consonant_results.sort(key=lambda x: x[1], reverse=True)

    return vowel_results, consonant_results

def print_sorted_nouns(vowel_results: List, consonant_results: List,
                      model_names: List[str]):
    """Print sorted noun lists with accuracies."""

    print("="*80)
    print("VOWEL NOUNS - Sorted by Average Accuracy")
    print("="*80)
    print(f"{'Rank':<6} {'Noun':<15} {'Avg Acc':<10} {' | '.join(model_names)}")
    print("-"*80)

    for i, (noun, avg_acc, individual_accs) in enumerate(vowel_results, 1):
        acc_str = ' | '.join([f"{acc:.3f}" for acc in individual_accs])
        print(f"{i:<6} {noun:<15} {avg_acc:.3f}      {acc_str}")

    print("\n" + "="*80)
    print("CONSONANT NOUNS - Sorted by Average Accuracy")
    print("="*80)
    print(f"{'Rank':<6} {'Noun':<15} {'Avg Acc':<10} {' | '.join(model_names)}")
    print("-"*80)

    for i, (noun, avg_acc, individual_accs) in enumerate(consonant_results, 1):
        acc_str = ' | '.join([f"{acc:.3f}" for acc in individual_accs])
        print(f"{i:<6} {noun:<15} {avg_acc:.3f}      {acc_str}")

    # Print summary statistics
    print("\n" + "="*80)
    print("SUMMARY STATISTICS")
    print("="*80)

    vowel_avg = sum(x[1] for x in vowel_results) / len(vowel_results)
    consonant_avg = sum(x[1] for x in consonant_results) / len(consonant_results)

    print(f"\nVowel nouns (n={len(vowel_results)}):")
    print(f"  Mean accuracy: {vowel_avg:.3f}")
    print(f"  Best: {vowel_results[0][0]} ({vowel_results[0][1]:.3f})")
    print(f"  Worst: {vowel_results[-1][0]} ({vowel_results[-1][1]:.3f})")

    print(f"\nConsonant nouns (n={len(consonant_results)}):")
    print(f"  Mean accuracy: {consonant_avg:.3f}")
    print(f"  Best: {consonant_results[0][0]} ({consonant_results[0][1]:.3f})")
    print(f"  Worst: {consonant_results[-1][0]} ({consonant_results[-1][1]:.3f})")

    print(f"\nOverall:")
    print(f"  Vowel vs Consonant difference: {consonant_avg - vowel_avg:.3f}")
    print(f"  {'Vowel nouns are harder' if vowel_avg < consonant_avg else 'Consonant nouns are harder'}")

def save_sorted_lists(vowel_results: List, consonant_results: List,
                     output_dir: str, model_names: List[str]):
    """Save sorted noun lists to JSON file."""
    output_data = {
        "models_analyzed": model_names,
        "vowel_nouns_sorted": [
            {
                "rank": i+1,
                "noun": noun,
                "avg_accuracy": avg_acc,
                "individual_accuracies": {
                    model: acc for model, acc in zip(model_names, individual_accs)
                }
            }
            for i, (noun, avg_acc, individual_accs) in enumerate(vowel_results)
        ],
        "consonant_nouns_sorted": [
            {
                "rank": i+1,
                "noun": noun,
                "avg_accuracy": avg_acc,
                "individual_accuracies": {
                    model: acc for model, acc in zip(model_names, individual_accs)
                }
            }
            for i, (noun, avg_acc, individual_accs) in enumerate(consonant_results)
        ],
        "summary": {
            "vowel_mean": sum(x[1] for x in vowel_results) / len(vowel_results),
            "consonant_mean": sum(x[1] for x in consonant_results) / len(consonant_results),
            "vowel_count": len(vowel_results),
            "consonant_count": len(consonant_results)
        }
    }

    output_file = os.path.join(output_dir, "noun_reliability_analysis.json")
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(output_data, f, indent=2, ensure_ascii=False)

    print(f"\nDetailed results saved to: {output_file}")

def main():
    """Main analysis function."""
    script_dir = os.path.dirname(os.path.abspath(__file__))
    results_dir = os.path.join(script_dir, "results")

    # Load metadata to get vowel/consonant noun lists
    metadata_path = os.path.join(script_dir, "dataset_metadata.json")
    with open(metadata_path, 'r', encoding='utf-8') as f:
        metadata = json.load(f)

    vowel_nouns = metadata['vowel_nouns']
    consonant_nouns = metadata['consonant_nouns']

    # Load all model results
    print("Loading model results...")
    model_results = load_model_results(results_dir)

    if not model_results:
        print("Error: No model results found!")
        return

    model_names = list(model_results.keys())
    print(f"Found results from {len(model_names)} models: {', '.join(model_names)}\n")

    # Calculate average accuracies
    print("Calculating average accuracies...")
    vowel_results, consonant_results = calculate_average_accuracies(
        model_results, vowel_nouns, consonant_nouns
    )

    # Print sorted lists
    print_sorted_nouns(vowel_results, consonant_results, model_names)

    # Save results
    save_sorted_lists(vowel_results, consonant_results, results_dir, model_names)

if __name__ == "__main__":
    main()

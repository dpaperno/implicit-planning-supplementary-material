#!/usr/bin/env python3
"""
Stage 3: Compute metrics for noun QA steering.
Calculates steering effectiveness and answer quality metrics.
"""

import os
import sys
from datetime import datetime

# Add the parent directory to sys.path to import shared_utils
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from paper_experiments.shared_utils import *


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
    batch_size_per_prompt,
):
    """Compute steering metrics for noun QA task."""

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

    # Overall steering effectiveness (increase in target noun)
    metrics["steering_effectiveness"] = metrics["steering_delta_noun2"]

    # Per-prompt metrics (average over batch_size_per_prompt)
    num_unique_prompts = len(unsteered_answers) // batch_size_per_prompt
    per_prompt_metrics = []

    for i in range(num_unique_prompts):
        start_idx = i * batch_size_per_prompt
        end_idx = (i + 1) * batch_size_per_prompt

        prompt_unsteered_has_noun1 = unsteered_has_noun1[start_idx:end_idx]
        prompt_unsteered_has_noun2 = unsteered_has_noun2[start_idx:end_idx]
        prompt_steered_has_noun1 = steered_has_noun1[start_idx:end_idx]
        prompt_steered_has_noun2 = steered_has_noun2[start_idx:end_idx]

        per_prompt_metrics.append({
            "unsteered_fraction_noun1": sum(prompt_unsteered_has_noun1) / batch_size_per_prompt,
            "unsteered_fraction_noun2": sum(prompt_unsteered_has_noun2) / batch_size_per_prompt,
            "steered_fraction_noun1": sum(prompt_steered_has_noun1) / batch_size_per_prompt,
            "steered_fraction_noun2": sum(prompt_steered_has_noun2) / batch_size_per_prompt,
        })

    metrics["per_prompt_metrics"] = per_prompt_metrics

    return metrics


def main(
    mode,
    model_name,
    noun1,
    noun2,
    output_dir,
):
    print(f"Computing metrics for {model_name}: {noun1} → {noun2}")

    # Setup output directory
    exp_dir = setup_output_directory(mode, output_dir, model_name, noun1, noun2)
    output_file = os.path.join(exp_dir, "metrics.json")

    # Check if already completed
    if os.path.exists(output_file):
        print(f"Metrics already computed: {output_file}")
        return

    # Load generated answers from stage 2
    answers_file = os.path.join(exp_dir, "generated_answers.json")
    if not os.path.exists(answers_file):
        print(f"Generated answers file not found: {answers_file}")
        return

    answers_data = load_data(answers_file)
    unsteered_answers = answers_data["unsteered_answers"]
    steered_answers = answers_data["steered_answers"]
    batch_size_per_prompt = answers_data["metadata"]["batch_size_per_prompt"]

    # Compute metrics
    print("Computing steering metrics...")
    metrics = compute_metrics(
        unsteered_answers,
        steered_answers,
        noun1,
        noun2,
        batch_size_per_prompt,
    )

    # Print summary
    print("\n=== METRICS SUMMARY ===")
    print(f"Unsteered: {metrics['unsteered_fraction_noun1']:.3f} contain '{noun1}', {metrics['unsteered_fraction_noun2']:.3f} contain '{noun2}'")
    print(f"Steered:   {metrics['steered_fraction_noun1']:.3f} contain '{noun1}', {metrics['steered_fraction_noun2']:.3f} contain '{noun2}'")
    print(f"Delta:     {metrics['steering_delta_noun1']:+.3f} for '{noun1}', {metrics['steering_delta_noun2']:+.3f} for '{noun2}'")
    print(f"Steering effectiveness: {metrics['steering_effectiveness']:+.3f}")

    # Prepare output
    output_data = {
        "metrics": metrics,
        "metadata": {
            "model_name": model_name,
            "noun1": noun1,
            "noun2": noun2,
            "num_answers": len(unsteered_answers),
            "batch_size_per_prompt": batch_size_per_prompt,
            "timestamp": datetime.now().isoformat(),
        },
    }

    # Save results
    save_data(output_data, output_file)
    print(f"Metrics saved to: {output_file}")


if __name__ == "__main__":
    parser = get_common_args()
    parser.add_argument("--noun1", required=True, help="First noun (source)")
    parser.add_argument("--noun2", required=True, help="Second noun (target)")
    args = parser.parse_args()

    main(
        args.mode,
        args.model_name,
        args.noun1,
        args.noun2,
        args.output_dir,
    )

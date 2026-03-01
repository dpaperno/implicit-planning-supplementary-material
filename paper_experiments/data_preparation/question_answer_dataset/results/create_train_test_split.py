#!/usr/bin/env python3
"""
Create train/test splits for the 15 noun pairs.
Randomly select 13 train and 5 test questions from good questions (2+ models correct).
"""

import json
import random
from pathlib import Path
from collections import defaultdict


# The 15 pairs
NOUN_PAIRS = [
    # Original 12
    ("eye", "heart"),
    ("eagle", "lion"),
    ("elephant", "whale"),
    ("owl", "shark"),
    ("artist", "teacher"),
    ("actor", "doctor"),
    ("athlete", "student"),
    ("author", "teacher"),  # Note: teacher appears twice
    ("airport", "hospital"),
    ("office", "school"),
    ("ocean", "river"),
    ("oak", "tree"),
    # Additional 3
    ("arrow", "star"),
    ("ear", "brain"),
    ("egg", "snake"),
]


def load_evaluations(results_dir):
    """Load all three model evaluations."""
    models = ["Gemma3_4B", "Llama3.2_3B", "Qwen3_8B"]
    evaluations = {}

    for model in models:
        eval_file = results_dir / f"{model}_evaluation.json"
        with open(eval_file, 'r') as f:
            evaluations[model] = json.load(f)

    return evaluations, models


def get_good_questions_for_noun(noun, evaluations, models):
    """Get questions that were answered correctly by 2+ models."""

    # Get questions from first model
    if noun not in evaluations[models[0]]['detailed_results']:
        print(f"Warning: {noun} not found in evaluation results")
        return []

    questions_data = evaluations[models[0]]['detailed_results'][noun]['detailed_results']
    num_questions = len(questions_data)

    good_questions = []

    for q_idx in range(num_questions):
        question_text = questions_data[q_idx]['question']

        # Count how many models got this correct
        num_correct = 0
        for model in models:
            try:
                result = evaluations[model]['detailed_results'][noun]['detailed_results'][q_idx]
                if result['contains_target']:
                    num_correct += 1
            except (KeyError, IndexError):
                pass

        # Include if 2+ models got it correct
        if num_correct >= 2:
            good_questions.append({
                'question': question_text,
                'num_models_correct': num_correct
            })

    return good_questions


def create_train_test_split(noun_pairs, evaluations, models, num_train=13, num_test=5, random_seed=42):
    """Create train/test splits for all nouns."""

    # Get unique nouns (teacher appears twice in pairs)
    unique_nouns = set()
    for vowel, consonant in noun_pairs:
        unique_nouns.add(vowel)
        unique_nouns.add(consonant)

    train_data = {}
    test_data = {}

    random.seed(random_seed)

    for noun in sorted(unique_nouns):
        # Get good questions
        good_questions = get_good_questions_for_noun(noun, evaluations, models)

        print(f"{noun}: {len(good_questions)} good questions")

        if len(good_questions) < num_train + num_test:
            print(f"  WARNING: Only {len(good_questions)} good questions, need {num_train + num_test}")
            print(f"  Will use all available questions")

            # Use as many as possible
            random.shuffle(good_questions)
            train_questions = good_questions[:num_train]
            test_questions = good_questions[num_train:num_train + num_test]
        else:
            # Randomly sample without replacement
            sampled = random.sample(good_questions, num_train + num_test)
            train_questions = sampled[:num_train]
            test_questions = sampled[num_train:]

        # Extract just the question text
        train_data[noun] = [q['question'] for q in train_questions]
        test_data[noun] = [q['question'] for q in test_questions]

        print(f"  Selected {len(train_data[noun])} train, {len(test_data[noun])} test")

    return train_data, test_data


def save_splits(train_data, test_data, output_dir):
    """Save train and test splits."""

    train_file = output_dir / "train" / "noun_qa.json"
    test_file = output_dir / "test" / "noun_qa.json"

    # Create directories
    train_file.parent.mkdir(parents=True, exist_ok=True)
    test_file.parent.mkdir(parents=True, exist_ok=True)

    # Save train
    with open(train_file, 'w') as f:
        json.dump(train_data, f, indent=2)

    print(f"\nSaved training data to: {train_file}")
    print(f"  Total nouns: {len(train_data)}")
    print(f"  Total questions: {sum(len(q) for q in train_data.values())}")

    # Save test
    with open(test_file, 'w') as f:
        json.dump(test_data, f, indent=2)

    print(f"\nSaved test data to: {test_file}")
    print(f"  Total nouns: {len(test_data)}")
    print(f"  Total questions: {sum(len(q) for q in test_data.values())}")


def print_summary(noun_pairs, train_data, test_data):
    """Print summary of the splits."""

    print("\n" + "="*80)
    print("TRAIN/TEST SPLIT SUMMARY")
    print("="*80)

    print(f"\n15 Noun Pairs (30 unique nouns):")
    for i, (vowel, consonant) in enumerate(noun_pairs, 1):
        vowel_train = len(train_data.get(vowel, []))
        vowel_test = len(test_data.get(vowel, []))
        consonant_train = len(train_data.get(consonant, []))
        consonant_test = len(test_data.get(consonant, []))

        print(f"{i:2d}. {vowel:12s} ({vowel_train} train, {vowel_test} test) <-> "
              f"{consonant:12s} ({consonant_train} train, {consonant_test} test)")

    # Check for duplicates
    unique_nouns = set()
    for vowel, consonant in noun_pairs:
        unique_nouns.add(vowel)
        unique_nouns.add(consonant)

    print(f"\nTotal unique nouns: {len(unique_nouns)}")
    print(f"Total training questions: {sum(len(q) for q in train_data.values())}")
    print(f"Total test questions: {sum(len(q) for q in test_data.values())}")

    # Note duplicates
    all_nouns_in_pairs = []
    for vowel, consonant in noun_pairs:
        all_nouns_in_pairs.extend([vowel, consonant])

    duplicates = [noun for noun in set(all_nouns_in_pairs)
                  if all_nouns_in_pairs.count(noun) > 1]

    if duplicates:
        print(f"\nNote: {', '.join(duplicates)} appears in multiple pairs")


def main():
    results_dir = Path(__file__).parent
    output_dir = Path(__file__).parent.parent.parent.parent / "data"

    print("Loading evaluation data...")
    evaluations, models = load_evaluations(results_dir)

    print(f"\nCreating train/test splits for {len(NOUN_PAIRS)} noun pairs...")
    print("="*80)

    train_data, test_data = create_train_test_split(
        NOUN_PAIRS,
        evaluations,
        models,
        num_train=13,
        num_test=5,
        random_seed=42
    )

    # Save the splits
    save_splits(train_data, test_data, output_dir)

    # Print summary
    print_summary(NOUN_PAIRS, train_data, test_data)

    # Save pair information
    pairs_file = results_dir / "selected_noun_pairs.json"
    pairs_data = {
        'pairs': [{'vowel': v, 'consonant': c} for v, c in NOUN_PAIRS],
        'num_pairs': len(NOUN_PAIRS),
        'num_unique_nouns': len(set(sum([[v, c] for v, c in NOUN_PAIRS], []))),
        'num_train_per_noun': 13,
        'num_test_per_noun': 5,
        'random_seed': 42,
    }

    with open(pairs_file, 'w') as f:
        json.dump(pairs_data, f, indent=2)

    print(f"\nSaved pair information to: {pairs_file}")


if __name__ == "__main__":
    main()

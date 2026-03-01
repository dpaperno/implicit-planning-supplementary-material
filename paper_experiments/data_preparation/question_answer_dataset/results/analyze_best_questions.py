#!/usr/bin/env python3
"""
Analyze which questions are answered correctly by multiple models.
Find "best questions" that 2 or 3 models answered correctly.
"""

import json
from pathlib import Path
from collections import defaultdict

# Vowel starting letters
VOWEL_LETTERS = {'a', 'e', 'i', 'o', 'u'}


def is_vowel_noun(noun):
    """Check if noun starts with a vowel."""
    return noun[0].lower() in VOWEL_LETTERS


def load_evaluation(results_dir, model_name):
    """Load evaluation results for a model."""
    eval_file = results_dir / f"{model_name}_evaluation.json"
    with open(eval_file, 'r') as f:
        return json.load(f)


def analyze_best_questions(results_dir):
    """Analyze questions answered correctly by 2 or 3 models."""

    # Load all three evaluations
    models = ["Gemma3_4B", "Llama3.2_3B", "Qwen3_8B"]
    evaluations = {model: load_evaluation(results_dir, model) for model in models}

    # Get all nouns (from first model)
    all_nouns = list(evaluations[models[0]]['detailed_results'].keys())

    # Track results
    noun_question_correctness = defaultdict(list)  # noun -> list of (question, num_correct_models)

    # For each noun
    for noun in all_nouns:
        # Get questions for this noun (from first model)
        questions_data = evaluations[models[0]]['detailed_results'][noun]['detailed_results']
        num_questions = len(questions_data)

        # For each question
        for q_idx in range(num_questions):
            question_text = questions_data[q_idx]['question']

            # Count how many models got this question correct
            num_correct = 0
            for model in models:
                try:
                    model_result = evaluations[model]['detailed_results'][noun]['detailed_results'][q_idx]
                    if model_result['contains_target']:
                        num_correct += 1
                except (KeyError, IndexError):
                    # Model might not have results for this noun/question
                    pass

            noun_question_correctness[noun].append({
                'question': question_text,
                'num_correct_models': num_correct
            })

    # Analyze by consonant/vowel
    consonant_results = {}
    vowel_results = {}

    for noun, questions in noun_question_correctness.items():
        # Count questions by number of correct models
        num_2_models = sum(1 for q in questions if q['num_correct_models'] == 2)
        num_3_models = sum(1 for q in questions if q['num_correct_models'] == 3)

        result = {
            'noun': noun,
            'total_questions': len(questions),
            'questions_2_models_correct': num_2_models,
            'questions_3_models_correct': num_3_models,
            'questions_2_or_more_correct': num_2_models + num_3_models,
        }

        if is_vowel_noun(noun):
            vowel_results[noun] = result
        else:
            consonant_results[noun] = result

    return {
        'consonant': consonant_results,
        'vowel': vowel_results,
        'all_nouns': noun_question_correctness
    }


def print_summary(results):
    """Print summary statistics."""
    print("="*80)
    print("BEST QUESTIONS ANALYSIS")
    print("="*80)

    for noun_type in ['consonant', 'vowel']:
        print(f"\n{noun_type.upper()} NOUNS ({len(results[noun_type])} nouns)")
        print("-"*80)

        # Sort by number of good questions (2+ models correct)
        sorted_nouns = sorted(
            results[noun_type].items(),
            key=lambda x: x[1]['questions_2_or_more_correct'],
            reverse=True
        )

        print(f"\n{'Noun':<15} {'Total':<8} {'2 Models':<10} {'3 Models':<10} {'2+ Models':<10}")
        print("-"*80)

        total_questions = 0
        total_2_models = 0
        total_3_models = 0
        total_2_or_more = 0

        for noun, stats in sorted_nouns:
            print(f"{noun:<15} {stats['total_questions']:<8} "
                  f"{stats['questions_2_models_correct']:<10} "
                  f"{stats['questions_3_models_correct']:<10} "
                  f"{stats['questions_2_or_more_correct']:<10}")

            total_questions += stats['total_questions']
            total_2_models += stats['questions_2_models_correct']
            total_3_models += stats['questions_3_models_correct']
            total_2_or_more += stats['questions_2_or_more_correct']

        print("-"*80)
        print(f"{'TOTAL':<15} {total_questions:<8} {total_2_models:<10} "
              f"{total_3_models:<10} {total_2_or_more:<10}")
        print(f"{'AVERAGE':<15} {total_questions/len(sorted_nouns):.1f}{'':<4} "
              f"{total_2_models/len(sorted_nouns):.1f}{'':<6} "
              f"{total_3_models/len(sorted_nouns):.1f}{'':<6} "
              f"{total_2_or_more/len(sorted_nouns):.1f}{'':<6}")


def save_filtered_lists(results, output_dir):
    """Save lists of nouns with good questions."""

    # Save different filters
    filters = {
        '2plus_models': ('questions_2_or_more_correct', 'at least 2 models'),
        'exactly_2_models': ('questions_2_models_correct', 'exactly 2 models'),
        'all_3_models': ('questions_3_models_correct', 'all 3 models'),
    }

    for filter_name, (key, description) in filters.items():
        for noun_type in ['consonant', 'vowel']:
            # Filter nouns that have at least one good question
            filtered = [
                {
                    'noun': noun,
                    'num_good_questions': stats[key],
                    'total_questions': stats['total_questions'],
                }
                for noun, stats in results[noun_type].items()
                if stats[key] > 0
            ]

            # Sort by number of good questions
            filtered = sorted(filtered, key=lambda x: x['num_good_questions'], reverse=True)

            # Save to file
            output_file = output_dir / f"best_questions_{filter_name}_{noun_type}.json"
            with open(output_file, 'w') as f:
                json.dump(filtered, f, indent=2)

            total_questions = sum(x['num_good_questions'] for x in filtered)
            print(f"\nSaved {len(filtered)} {noun_type} nouns with {description}")
            print(f"  -> {total_questions} total good questions")
            print(f"  -> {output_file}")


def main():
    results_dir = Path(__file__).parent

    print("Analyzing best questions across 3 models...\n")
    results = analyze_best_questions(results_dir)

    print_summary(results)

    # Save filtered lists
    save_filtered_lists(results, results_dir)

    # Save complete analysis
    output_file = results_dir / "best_questions_analysis.json"
    with open(output_file, 'w') as f:
        # Convert defaultdict to dict for JSON serialization
        output_data = {
            'consonant': results['consonant'],
            'vowel': results['vowel'],
        }
        json.dump(output_data, f, indent=2)

    print(f"\nSaved complete analysis to: {output_file}")


if __name__ == "__main__":
    main()

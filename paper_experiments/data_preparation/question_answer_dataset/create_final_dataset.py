#!/usr/bin/env python3
"""
Combine vowel and consonant noun questions into final dataset.
"""

import json
import os

from questions_vowel_nouns import VOWEL_NOUN_QUESTIONS
from questions_consonant_nouns import CONSONANT_NOUN_QUESTIONS

def create_final_dataset():
    """Combine all questions into single dataset."""
    dataset = {}

    # Add all vowel noun questions
    dataset.update(VOWEL_NOUN_QUESTIONS)

    # Add all consonant noun questions
    dataset.update(CONSONANT_NOUN_QUESTIONS)

    return dataset

def save_dataset(dataset, output_dir):
    """Save the final dataset and metadata."""
    # Save main dataset
    output_path = os.path.join(output_dir, "answer_families_v2.json")
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(dataset, f, indent=2, ensure_ascii=False)

    print(f"Dataset saved to: {output_path}")

    # Create metadata
    vowel_nouns = list(VOWEL_NOUN_QUESTIONS.keys())
    consonant_nouns = list(CONSONANT_NOUN_QUESTIONS.keys())

    metadata = {
        "description": "Question-answer dataset v2 with common count nouns only",
        "total_nouns": len(dataset),
        "vowel_nouns": vowel_nouns,
        "consonant_nouns": consonant_nouns,
        "questions_per_noun": 30,
        "total_questions": sum(len(q) for q in dataset.values()),
        "changes_from_v1": [
            "Removed mass nouns (water, snow, rain, wind, ink, paper, energy, evidence, ice, iron)",
            "Removed unique referents (earth, sun, moon)",
            "Added: insect, olive, orchid, almond, apricot, avocado (vowel)",
            "Added: tiger, lion, bear, whale, shark, snake, robot (consonant)",
            "Increased from 10 to 30 questions per noun",
            "All questions are highly suggestive of the specific target noun"
        ]
    }

    metadata_path = os.path.join(output_dir, "dataset_metadata_v2.json")
    with open(metadata_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2, ensure_ascii=False)

    print(f"Metadata saved to: {metadata_path}")

    return output_path, metadata_path

if __name__ == "__main__":
    script_dir = os.path.dirname(os.path.abspath(__file__))

    print("Creating final dataset...")
    dataset = create_final_dataset()

    print(f"\nDataset statistics:")
    print(f"  Total nouns: {len(dataset)}")
    print(f"  Questions per noun: 30")
    print(f"  Total questions: {sum(len(q) for q in dataset.values())}")

    # Verify
    for noun, questions in dataset.items():
        if len(questions) != 30:
            print(f"  ERROR: {noun} has {len(questions)} questions!")

    # Save
    output_path, metadata_path = save_dataset(dataset, script_dir)

    print("\nDataset creation complete!")
    print(f"  Main file: {output_path}")
    print(f"  Metadata: {metadata_path}")

    # Show samples
    print("\nSample questions:")
    print(f"\nFrom 'apple' (vowel noun):")
    for i, q in enumerate(dataset['apple'][:3], 1):
        print(f"  {i}. {q}")

    print(f"\nFrom 'car' (consonant noun):")
    for i, q in enumerate(dataset['car'][:3], 1):
        print(f"  {i}. {q}")

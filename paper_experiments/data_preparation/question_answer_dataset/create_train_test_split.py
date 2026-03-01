#!/usr/bin/env python3
"""
Create train/test split for the 30 selected nouns in final pairings.
Randomly split 30 questions into 20 train and 10 test.
"""

import json
import os
import random

def load_final_pairs(pairings_file):
    """Load the final 15 noun pairs."""
    with open(pairings_file, 'r', encoding='utf-8') as f:
        data = json.load(f)

    pairs = data['final_pairings']

    # Extract all 30 nouns (15 vowel + 15 consonant)
    vowel_nouns = [p['vowel_noun'] for p in pairs]
    consonant_nouns = [p['consonant_noun'] for p in pairs]

    return vowel_nouns, consonant_nouns, pairs

def load_full_dataset(dataset_file):
    """Load the full question-answer dataset."""
    with open(dataset_file, 'r', encoding='utf-8') as f:
        return json.load(f)

def create_train_test_split(dataset, selected_nouns, train_size=20, test_size=10, seed=42):
    """
    Split questions for selected nouns into train and test sets.

    Args:
        dataset: Full dataset dictionary {noun: [questions]}
        selected_nouns: List of nouns to include
        train_size: Number of questions for training
        test_size: Number of questions for testing
        seed: Random seed for reproducibility

    Returns:
        Tuple of (train_data, test_data) dictionaries
    """
    random.seed(seed)

    train_data = {}
    test_data = {}

    for noun in selected_nouns:
        if noun not in dataset:
            print(f"Warning: {noun} not found in dataset!")
            continue

        questions = dataset[noun]

        if len(questions) != 30:
            print(f"Warning: {noun} has {len(questions)} questions, expected 30!")

        # Randomly shuffle and split
        shuffled = questions.copy()
        random.shuffle(shuffled)

        train_data[noun] = shuffled[:train_size]
        test_data[noun] = shuffled[train_size:train_size + test_size]

        print(f"{noun}: {len(train_data[noun])} train, {len(test_data[noun])} test")

    return train_data, test_data

def save_split_data(train_data, test_data, output_dir):
    """Save train and test data to separate directories."""
    train_dir = os.path.join(output_dir, "train")
    test_dir = os.path.join(output_dir, "test")

    os.makedirs(train_dir, exist_ok=True)
    os.makedirs(test_dir, exist_ok=True)

    # Save train data
    train_file = os.path.join(train_dir, "noun_qa_train.json")
    with open(train_file, 'w', encoding='utf-8') as f:
        json.dump(train_data, f, indent=2, ensure_ascii=False)
    print(f"\nTrain data saved to: {train_file}")

    # Save test data
    test_file = os.path.join(test_dir, "noun_qa_test.json")
    with open(test_file, 'w', encoding='utf-8') as f:
        json.dump(test_data, f, indent=2, ensure_ascii=False)
    print(f"Test data saved to: {test_file}")

    return train_file, test_file

def main():
    """Main function."""
    # Paths
    script_dir = os.path.dirname(os.path.abspath(__file__))
    pairings_file = os.path.join(script_dir, "results", "improved_noun_pairings.json")
    dataset_file = os.path.join(script_dir, "answer_families.json")

    # Output to paper_experiments/data/
    # script_dir is question_answer_dataset, need to go up to paper_experiments then down to data
    paper_experiments_dir = os.path.dirname(os.path.dirname(script_dir))
    output_dir = os.path.join(paper_experiments_dir, "data")

    print("Loading final noun pairings...")
    vowel_nouns, consonant_nouns, pairs = load_final_pairs(pairings_file)

    print(f"\nFound {len(vowel_nouns)} vowel nouns and {len(consonant_nouns)} consonant nouns")
    print(f"Total: {len(vowel_nouns) + len(consonant_nouns)} nouns")

    print("\nVowel nouns:", vowel_nouns)
    print("Consonant nouns:", consonant_nouns)

    print("\nLoading full dataset...")
    dataset = load_full_dataset(dataset_file)

    print(f"Full dataset has {len(dataset)} nouns")

    # Combine all selected nouns
    selected_nouns = vowel_nouns + consonant_nouns

    print(f"\nCreating train/test split for {len(selected_nouns)} selected nouns...")
    train_data, test_data = create_train_test_split(dataset, selected_nouns)

    print(f"\nTrain data: {len(train_data)} nouns, {sum(len(q) for q in train_data.values())} questions")
    print(f"Test data: {len(test_data)} nouns, {sum(len(q) for q in test_data.values())} questions")

    print("\nSaving split data...")
    train_file, test_file = save_split_data(train_data, test_data, output_dir)

    # Save metadata
    metadata = {
        "description": "Train/test split for noun QA steering experiments",
        "num_pairs": len(pairs),
        "num_nouns": len(selected_nouns),
        "vowel_nouns": vowel_nouns,
        "consonant_nouns": consonant_nouns,
        "pairs": pairs,
        "train_size_per_noun": 20,
        "test_size_per_noun": 10,
        "random_seed": 42,
        "total_train_questions": sum(len(q) for q in train_data.values()),
        "total_test_questions": sum(len(q) for q in test_data.values())
    }

    metadata_file = os.path.join(output_dir, "noun_qa_split_metadata.json")
    with open(metadata_file, 'w', encoding='utf-8') as f:
        json.dump(metadata, f, indent=2, ensure_ascii=False)

    print(f"Metadata saved to: {metadata_file}")

    print("\n" + "="*60)
    print("SUMMARY")
    print("="*60)
    print(f"Selected nouns: {len(selected_nouns)}")
    print(f"Train questions: {metadata['total_train_questions']}")
    print(f"Test questions: {metadata['total_test_questions']}")
    print("="*60)

if __name__ == "__main__":
    main()

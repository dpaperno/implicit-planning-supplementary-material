#!/usr/bin/env python3
"""
Create improved semantic pairings of reliable vowel and consonant nouns.
Hand-curated for better similarity.
"""

import json
import os

def create_improved_pairings():
    """
    Create 15 main pairs + 3 spare pairs with improved semantic similarity.
    """

    # 15 Main Pairs - optimized for semantic similarity
    main_pairings = [
        {
            "pair_id": 1,
            "vowel_noun": "airport",
            "consonant_noun": "hospital",
            "category": "public service buildings",
            "rationale": "Both are essential public buildings where people go for critical services"
        },
        {
            "pair_id": 2,
            "vowel_noun": "apple",
            "consonant_noun": "tree",
            "category": "food/nature",
            "rationale": "Apples grow on trees - direct source relationship"
        },
        {
            "pair_id": 3,
            "vowel_noun": "eye",
            "consonant_noun": "heart",
            "category": "body parts - vital organs",
            "rationale": "Both essential organs, common in idioms (heart of the matter, eye of the storm)"
        },
        {
            "pair_id": 4,
            "vowel_noun": "ear",
            "consonant_noun": "brain",
            "category": "body parts - sensory/cognition",
            "rationale": "Ear is sensory input, brain processes information - connected system"
        },
        {
            "pair_id": 5,
            "vowel_noun": "eagle",
            "consonant_noun": "lion",
            "category": "animals - apex predators",
            "rationale": "Both are majestic, powerful animals symbolizing strength and freedom"
        },
        {
            "pair_id": 6,
            "vowel_noun": "owl",
            "consonant_noun": "shark",
            "category": "animals - predators",
            "rationale": "Both are efficient predators in their domains (air/water)"
        },
        {
            "pair_id": 7,
            "vowel_noun": "elephant",
            "consonant_noun": "whale",
            "category": "animals - largest",
            "rationale": "Largest land animal paired with largest sea animal"
        },
        {
            "pair_id": 8,
            "vowel_noun": "artist",
            "consonant_noun": "teacher",
            "category": "professions - creative/educational",
            "rationale": "Both involve creativity, education, and skill development"
        },
        {
            "pair_id": 9,
            "vowel_noun": "author",
            "consonant_noun": "doctor",
            "category": "professions - learned",
            "rationale": "Both require extensive training and expertise in their fields"
        },
        {
            "pair_id": 10,
            "vowel_noun": "athlete",
            "consonant_noun": "student",
            "category": "people - training/learning",
            "rationale": "Both are in dedicated training/learning environments"
        },
        {
            "pair_id": 11,
            "vowel_noun": "actor",
            "consonant_noun": "child",
            "category": "people - performance/youth",
            "rationale": "Actors often portray children; child actors common in entertainment"
        },
        {
            "pair_id": 12,
            "vowel_noun": "office",
            "consonant_noun": "school",
            "category": "places - institutional buildings",
            "rationale": "Both are daily institutional environments for work/learning"
        },
        {
            "pair_id": 13,
            "vowel_noun": "ocean",
            "consonant_noun": "mountain",
            "category": "nature - major landmarks",
            "rationale": "Major natural features - ocean depths vs mountain heights"
        },
        {
            "pair_id": 14,
            "vowel_noun": "oak",
            "consonant_noun": "forest",
            "category": "nature - trees/woodland",
            "rationale": "Oak trees are iconic components of forests"
        },
        {
            "pair_id": 15,
            "vowel_noun": "orange",
            "consonant_noun": "garden",
            "category": "food/nature",
            "rationale": "Oranges grow in gardens/orchards"
        }
    ]

    # 3 Spare Pairs - alternative pairings
    spare_pairings = [
        {
            "pair_id": 16,
            "vowel_noun": "eye",
            "consonant_noun": "nose",
            "category": "body parts - facial sensory",
            "rationale": "Alternative: Both are facial sensory organs (alternative to eye-heart)",
            "alternative_to": 3
        },
        {
            "pair_id": 17,
            "vowel_noun": "owl",
            "consonant_noun": "snake",
            "category": "animals - nocturnal",
            "rationale": "Alternative: Both are nocturnal hunters (alternative to owl-shark)",
            "alternative_to": 6
        },
        {
            "pair_id": 18,
            "vowel_noun": "ocean",
            "consonant_noun": "river",
            "category": "nature - water bodies",
            "rationale": "Alternative: Both are water bodies (alternative to ocean-mountain)",
            "alternative_to": 13
        }
    ]

    return main_pairings, spare_pairings

def load_accuracies(results_dir: str):
    """Load accuracy data for the nouns."""
    analysis_file = os.path.join(results_dir, "noun_reliability_analysis.json")
    with open(analysis_file, 'r', encoding='utf-8') as f:
        data = json.load(f)

    # Create lookup dictionaries
    vowel_acc = {item['noun']: item['avg_accuracy']
                 for item in data['vowel_nouns_sorted']}
    consonant_acc = {item['noun']: item['avg_accuracy']
                     for item in data['consonant_nouns_sorted']}

    return vowel_acc, consonant_acc

def print_pairings(main_pairs, spare_pairs, vowel_acc, consonant_acc):
    """Print the improved pairings."""
    print("\n" + "="*100)
    print("IMPROVED NOUN PAIRINGS - 15 Main Pairs + 3 Spare Pairs")
    print("="*100)

    print("\n" + "-"*100)
    print("MAIN PAIRINGS (15)")
    print("-"*100)
    print(f"{'#':<4} {'Vowel':<12} {'V-Acc':<8} {'<->':<5} {'Consonant':<12} {'C-Acc':<8} {'Category':<30}")
    print("-"*100)

    for pair in main_pairs:
        v_noun = pair['vowel_noun']
        c_noun = pair['consonant_noun']
        v_acc = vowel_acc.get(v_noun, 0)
        c_acc = consonant_acc.get(c_noun, 0)

        print(f"{pair['pair_id']:<4} {v_noun:<12} {v_acc:.3f}    <->  "
              f"{c_noun:<12} {c_acc:.3f}    {pair['category']:<30}")

    print("\n" + "-"*100)
    print("SPARE PAIRINGS (3)")
    print("-"*100)
    print(f"{'#':<4} {'Vowel':<12} {'V-Acc':<8} {'<->':<5} {'Consonant':<12} {'C-Acc':<8} {'Note':<30}")
    print("-"*100)

    for pair in spare_pairs:
        v_noun = pair['vowel_noun']
        c_noun = pair['consonant_noun']
        v_acc = vowel_acc.get(v_noun, 0)
        c_acc = consonant_acc.get(c_noun, 0)

        print(f"{pair['pair_id']:<4} {v_noun:<12} {v_acc:.3f}    <->  "
              f"{c_noun:<12} {c_acc:.3f}    Alternative to #{pair['alternative_to']}")

    print("="*100)

    # Print rationales
    print("\n" + "="*100)
    print("PAIRING RATIONALES")
    print("="*100)

    print("\nMain Pairs:")
    for pair in main_pairs:
        print(f"\n{pair['pair_id']:2d}. {pair['vowel_noun']} <-> {pair['consonant_noun']}")
        print(f"    {pair['rationale']}")

    print("\n\nSpare Pairs:")
    for pair in spare_pairs:
        print(f"\n{pair['pair_id']:2d}. {pair['vowel_noun']} <-> {pair['consonant_noun']}")
        print(f"    {pair['rationale']}")

    # Calculate statistics
    print("\n" + "="*100)
    print("STATISTICS")
    print("="*100)

    main_vowel_accs = [vowel_acc.get(p['vowel_noun'], 0) for p in main_pairs]
    main_consonant_accs = [consonant_acc.get(p['consonant_noun'], 0) for p in main_pairs]

    print(f"\nMain Pairs (n=15):")
    print(f"  Vowel nouns - Mean accuracy: {sum(main_vowel_accs)/len(main_vowel_accs):.3f}")
    print(f"  Consonant nouns - Mean accuracy: {sum(main_consonant_accs)/len(main_consonant_accs):.3f}")
    print(f"  Overall mean: {(sum(main_vowel_accs) + sum(main_consonant_accs))/(2*len(main_pairs)):.3f}")

    spare_vowel_accs = [vowel_acc.get(p['vowel_noun'], 0) for p in spare_pairs]
    spare_consonant_accs = [consonant_acc.get(p['consonant_noun'], 0) for p in spare_pairs]

    print(f"\nSpare Pairs (n=3):")
    print(f"  Vowel nouns - Mean accuracy: {sum(spare_vowel_accs)/len(spare_vowel_accs):.3f}")
    print(f"  Consonant nouns - Mean accuracy: {sum(spare_consonant_accs)/len(spare_consonant_accs):.3f}")

def save_pairings(main_pairs, spare_pairs, vowel_acc, consonant_acc, output_dir):
    """Save improved pairings to JSON."""

    # Add accuracy data to pairs
    main_with_acc = []
    for pair in main_pairs:
        pair_copy = pair.copy()
        pair_copy['vowel_accuracy'] = vowel_acc.get(pair['vowel_noun'], 0)
        pair_copy['consonant_accuracy'] = consonant_acc.get(pair['consonant_noun'], 0)
        main_with_acc.append(pair_copy)

    spare_with_acc = []
    for pair in spare_pairs:
        pair_copy = pair.copy()
        pair_copy['vowel_accuracy'] = vowel_acc.get(pair['vowel_noun'], 0)
        pair_copy['consonant_accuracy'] = consonant_acc.get(pair['consonant_noun'], 0)
        spare_with_acc.append(pair_copy)

    output_data = {
        "description": "Improved semantic pairings of reliable vowel and consonant nouns",
        "threshold": 0.5,
        "num_main_pairs": len(main_pairs),
        "num_spare_pairs": len(spare_pairs),
        "main_pairings": main_with_acc,
        "spare_pairings": spare_with_acc,
        "notes": [
            "All nouns have >50% average accuracy across 3 models",
            "Pairings optimized for semantic similarity",
            "Spare pairs provide alternatives to some main pairs"
        ]
    }

    output_file = os.path.join(output_dir, "improved_noun_pairings.json")
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(output_data, f, indent=2, ensure_ascii=False)

    print(f"\nImproved pairings saved to: {output_file}")

def main():
    """Main function."""
    script_dir = os.path.dirname(os.path.abspath(__file__))
    results_dir = os.path.join(script_dir, "results")

    # Create improved pairings
    print("Creating improved semantic pairings...")
    main_pairs, spare_pairs = create_improved_pairings()

    # Load accuracy data
    print("Loading accuracy data...")
    vowel_acc, consonant_acc = load_accuracies(results_dir)

    # Print pairings
    print_pairings(main_pairs, spare_pairs, vowel_acc, consonant_acc)

    # Save to file
    save_pairings(main_pairs, spare_pairs, vowel_acc, consonant_acc, results_dir)

if __name__ == "__main__":
    main()

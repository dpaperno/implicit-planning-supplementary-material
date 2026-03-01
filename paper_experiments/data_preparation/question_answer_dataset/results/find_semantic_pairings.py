#!/usr/bin/env python3
"""
Find semantically similar vowel-consonant noun pairings.
Filter for nouns with 18+ good questions (2+ models correct).
"""

import json
from pathlib import Path


def load_filtered_nouns(results_dir, min_good_questions=18):
    """Load nouns filtered by minimum number of good questions."""

    # Load 2plus filtering results
    consonant_file = results_dir / "best_questions_2plus_models_consonant.json"
    vowel_file = results_dir / "best_questions_2plus_models_vowel.json"

    with open(consonant_file, 'r') as f:
        consonant_nouns = json.load(f)

    with open(vowel_file, 'r') as f:
        vowel_nouns = json.load(f)

    # Filter by minimum good questions
    consonant_filtered = [n for n in consonant_nouns if n['num_good_questions'] >= min_good_questions]
    vowel_filtered = [n for n in vowel_nouns if n['num_good_questions'] >= min_good_questions]

    return consonant_filtered, vowel_filtered


def create_semantic_pairings(consonant_nouns, vowel_nouns):
    """Create semantically similar pairings between vowel and consonant nouns."""

    # Define semantic categories and manual pairings
    pairings = []

    # Category: Body parts
    pairings.append({
        'category': 'Body parts',
        'vowel': 'eye',
        'consonant': 'heart',
        'reasoning': 'Both vital organs'
    })

    pairings.append({
        'category': 'Body parts',
        'vowel': 'ear',
        'consonant': 'nose',
        'reasoning': 'Both sensory organs on the face'
    })

    # Category: Animals
    pairings.append({
        'category': 'Animals',
        'vowel': 'eagle',
        'consonant': 'lion',
        'reasoning': 'Both powerful predators (air vs land)'
    })

    pairings.append({
        'category': 'Animals',
        'vowel': 'elephant',
        'consonant': 'whale',
        'reasoning': 'Both largest animals in their domains (land vs sea)'
    })

    pairings.append({
        'category': 'Animals',
        'vowel': 'owl',
        'consonant': 'shark',
        'reasoning': 'Both nocturnal/deep predators'
    })

    # Category: Food
    pairings.append({
        'category': 'Food',
        'vowel': 'apple',
        'consonant': 'orange',  # Wait, orange is vowel!
        'reasoning': 'Both common fruits'
    })

    pairings.append({
        'category': 'Food',
        'vowel': 'egg',
        'consonant': 'bread',  # Need to check if bread has 18+
        'reasoning': 'Both breakfast staples'
    })

    # Category: Professions
    pairings.append({
        'category': 'Professions',
        'vowel': 'artist',
        'consonant': 'teacher',
        'reasoning': 'Both creative/educational professions'
    })

    pairings.append({
        'category': 'Professions',
        'vowel': 'actor',
        'consonant': 'doctor',
        'reasoning': 'Both high-profile professions (entertainment vs medical)'
    })

    pairings.append({
        'category': 'Professions',
        'vowel': 'athlete',
        'consonant': 'student',
        'reasoning': 'Both require training and development'
    })

    pairings.append({
        'category': 'Professions',
        'vowel': 'author',
        'consonant': 'teacher',
        'reasoning': 'Both work with knowledge and communication'
    })

    # Category: Places/Buildings
    pairings.append({
        'category': 'Places',
        'vowel': 'airport',
        'consonant': 'hospital',
        'reasoning': 'Both large public facilities providing essential services'
    })

    pairings.append({
        'category': 'Places',
        'vowel': 'office',
        'consonant': 'school',
        'reasoning': 'Both workplaces/learning spaces'
    })

    # Category: Nature
    pairings.append({
        'category': 'Nature',
        'vowel': 'ocean',
        'consonant': 'river',
        'reasoning': 'Both bodies of water'
    })

    pairings.append({
        'category': 'Nature',
        'vowel': 'oak',
        'consonant': 'tree',
        'reasoning': 'Oak is a type of tree'
    })

    # Category: Objects/Tools
    pairings.append({
        'category': 'Objects',
        'vowel': 'arrow',
        'consonant': 'sword',  # Need to check if sword has 18+
        'reasoning': 'Both ancient weapons'
    })

    return pairings


def validate_pairings(pairings, consonant_nouns, vowel_nouns):
    """Validate that paired nouns are in the filtered lists."""

    consonant_set = {n['noun'] for n in consonant_nouns}
    vowel_set = {n['noun'] for n in vowel_nouns}

    # Get question counts
    consonant_counts = {n['noun']: n['num_good_questions'] for n in consonant_nouns}
    vowel_counts = {n['noun']: n['num_good_questions'] for n in vowel_nouns}

    valid_pairings = []
    invalid_pairings = []

    for pairing in pairings:
        vowel_noun = pairing['vowel']
        consonant_noun = pairing['consonant']

        vowel_valid = vowel_noun in vowel_set
        consonant_valid = consonant_noun in consonant_set

        if vowel_valid and consonant_valid:
            pairing['vowel_questions'] = vowel_counts[vowel_noun]
            pairing['consonant_questions'] = consonant_counts[consonant_noun]
            valid_pairings.append(pairing)
        else:
            pairing['vowel_valid'] = vowel_valid
            pairing['consonant_valid'] = consonant_valid
            if vowel_valid:
                pairing['vowel_questions'] = vowel_counts[vowel_noun]
            if consonant_valid:
                pairing['consonant_questions'] = consonant_counts[consonant_noun]
            invalid_pairings.append(pairing)

    return valid_pairings, invalid_pairings


def print_pairings(valid_pairings, invalid_pairings, consonant_nouns, vowel_nouns):
    """Print pairing results."""

    print("="*100)
    print("SEMANTIC VOWEL-CONSONANT PAIRINGS (18+ Good Questions)")
    print("="*100)

    print(f"\nAvailable nouns:")
    print(f"  Consonant: {len(consonant_nouns)} nouns")
    print(f"  Vowel: {len(vowel_nouns)} nouns")

    print("\n" + "-"*100)
    print("VALID PAIRINGS")
    print("-"*100)

    for p in valid_pairings:
        print(f"\n{p['category']}: {p['vowel'].upper()} ({p['vowel_questions']} Q) <-> "
              f"{p['consonant'].upper()} ({p['consonant_questions']} Q)")
        print(f"  Reasoning: {p['reasoning']}")

    if invalid_pairings:
        print("\n" + "-"*100)
        print("INVALID PAIRINGS (not enough good questions)")
        print("-"*100)

        for p in invalid_pairings:
            status = []
            if not p.get('vowel_valid'):
                status.append(f"vowel '{p['vowel']}' excluded")
            if not p.get('consonant_valid'):
                status.append(f"consonant '{p['consonant']}' excluded")

            print(f"\n{p['category']}: {p['vowel']} <-> {p['consonant']}")
            print(f"  Issue: {', '.join(status)}")
            print(f"  Reasoning: {p['reasoning']}")

    print("\n" + "-"*100)
    print(f"Total valid pairings: {len(valid_pairings)}")
    print(f"Total invalid pairings: {len(invalid_pairings)}")

    # Print available nouns by category
    print("\n" + "="*100)
    print("AVAILABLE NOUNS BY CATEGORY (for finding more pairings)")
    print("="*100)

    consonant_names = sorted([n['noun'] for n in consonant_nouns])
    vowel_names = sorted([n['noun'] for n in vowel_nouns])

    print(f"\nConsonant nouns ({len(consonant_names)}):")
    print(", ".join(consonant_names))

    print(f"\nVowel nouns ({len(vowel_names)}):")
    print(", ".join(vowel_names))


def main():
    results_dir = Path(__file__).parent

    print("Loading filtered nouns (18+ good questions)...\n")
    consonant_nouns, vowel_nouns = load_filtered_nouns(results_dir, min_good_questions=18)

    print(f"Found {len(consonant_nouns)} consonant nouns and {len(vowel_nouns)} vowel nouns")

    # Create pairings
    pairings = create_semantic_pairings(consonant_nouns, vowel_nouns)

    # Validate pairings
    valid_pairings, invalid_pairings = validate_pairings(pairings, consonant_nouns, vowel_nouns)

    # Print results
    print_pairings(valid_pairings, invalid_pairings, consonant_nouns, vowel_nouns)

    # Save valid pairings
    output_file = results_dir / "semantic_pairings_18plus.json"
    with open(output_file, 'w') as f:
        json.dump(valid_pairings, f, indent=2)

    print(f"\nSaved valid pairings to: {output_file}")


if __name__ == "__main__":
    main()

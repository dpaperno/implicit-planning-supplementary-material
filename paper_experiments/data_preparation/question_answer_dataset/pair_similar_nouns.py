#!/usr/bin/env python3
"""
Pair reliable vowel nouns with most similar reliable consonant nouns.
Uses semantic similarity based on embeddings.
"""

import json
import os
import numpy as np
from typing import List, Tuple, Dict

def load_reliability_data(results_dir: str) -> Dict:
    """Load the noun reliability analysis."""
    analysis_file = os.path.join(results_dir, "noun_reliability_analysis.json")
    with open(analysis_file, 'r', encoding='utf-8') as f:
        return json.load(f)

def get_reliable_nouns(reliability_data: Dict, threshold: float = 0.5) -> Tuple[List, List]:
    """
    Get reliable nouns above threshold.

    Returns:
        Tuple of (reliable_vowel_nouns, reliable_consonant_nouns)
        Each is a list of (noun, accuracy) tuples
    """
    vowel_nouns = [
        (item['noun'], item['avg_accuracy'])
        for item in reliability_data['vowel_nouns_sorted']
        if item['avg_accuracy'] > threshold
    ]

    consonant_nouns = [
        (item['noun'], item['avg_accuracy'])
        for item in reliability_data['consonant_nouns_sorted']
        if item['avg_accuracy'] > threshold
    ]

    return vowel_nouns, consonant_nouns

def compute_simple_similarity(noun1: str, noun2: str) -> float:
    """
    Compute semantic similarity using a simple approach.
    Categories: body parts, animals, objects, places, people/professions, nature, abstract
    """
    categories = {
        'body_parts': ['eye', 'ear', 'arm', 'nose', 'hand', 'foot', 'head', 'mouth', 'face', 'brain', 'heart'],
        'animals': ['eagle', 'owl', 'elephant', 'octopus', 'eel', 'otter', 'dog', 'lion', 'whale', 'shark', 'snake', 'tiger', 'bear'],
        'people': ['artist', 'author', 'actor', 'athlete', 'engineer', 'uncle', 'doctor', 'teacher', 'student', 'child', 'parent', 'friend'],
        'places': ['airport', 'office', 'ocean', 'island', 'city', 'country', 'hospital', 'school', 'house', 'mountain', 'river', 'bridge', 'forest', 'desert', 'beach', 'lake', 'road', 'garden'],
        'objects': ['apple', 'egg', 'oak', 'orange', 'arrow', 'engine', 'anchor', 'ant', 'umbrella', 'elevator', 'oven', 'onion', 'envelope', 'album', 'car', 'computer', 'book', 'chair', 'table', 'phone', 'window', 'door', 'pencil', 'robot'],
        'nature': ['tree', 'star', 'cloud', 'fire', 'stone'],
        'food': ['apple', 'egg', 'orange', 'onion', 'olive', 'orchid', 'almond', 'apricot', 'avocado'],
        'abstract': ['idea', 'opinion', 'emotion', 'answer', 'error', 'effort', 'event', 'entrance', 'exit']
    }

    # Find categories for each noun
    cats1 = [cat for cat, nouns in categories.items() if noun1 in nouns]
    cats2 = [cat for cat, nouns in categories.items() if noun2 in nouns]

    # If they share a category, high similarity
    shared_cats = set(cats1) & set(cats2)
    if shared_cats:
        return 0.9  # High similarity for same category

    # Special cross-category similarities
    cross_similarities = {
        ('people', 'places'): 0.5,  # doctors work in hospitals, teachers in schools
        ('animals', 'nature'): 0.4,
        ('animals', 'places'): 0.3,
        ('food', 'objects'): 0.6,
        ('food', 'nature'): 0.5,
    }

    for (cat1, cat2), sim in cross_similarities.items():
        if (cat1 in cats1 and cat2 in cats2) or (cat2 in cats1 and cat1 in cats2):
            return sim

    # Default low similarity
    return 0.1

def try_embedding_similarity(noun1: str, noun2: str) -> float:
    """
    Try to compute similarity using sentence transformers.
    Falls back to simple similarity if not available.
    """
    try:
        from sentence_transformers import SentenceTransformer
        import torch

        # Load a lightweight model
        model = SentenceTransformer('all-MiniLM-L6-v2')

        # Get embeddings
        emb1 = model.encode([noun1], convert_to_tensor=True)
        emb2 = model.encode([noun2], convert_to_tensor=True)

        # Compute cosine similarity
        similarity = torch.nn.functional.cosine_similarity(emb1, emb2).item()

        return similarity
    except ImportError:
        # Fall back to simple similarity
        return compute_simple_similarity(noun1, noun2)

def find_best_pairs(vowel_nouns: List[Tuple], consonant_nouns: List[Tuple],
                   use_embeddings: bool = True) -> List[Dict]:
    """
    Find best pairing of vowel and consonant nouns based on similarity.

    Args:
        vowel_nouns: List of (noun, accuracy) tuples
        consonant_nouns: List of (noun, accuracy) tuples
        use_embeddings: Whether to try using embeddings (falls back if unavailable)

    Returns:
        List of pairing dictionaries with vowel noun, consonant noun, and similarity
    """
    pairings = []
    used_consonants = set()

    # Try to load embedding model once
    embedding_model = None
    if use_embeddings:
        try:
            from sentence_transformers import SentenceTransformer
            embedding_model = SentenceTransformer('all-MiniLM-L6-v2')
            print("Using sentence-transformers for similarity computation")
        except ImportError:
            print("sentence-transformers not available, using category-based similarity")

    for vowel_noun, vowel_acc in vowel_nouns:
        best_match = None
        best_similarity = -1

        for consonant_noun, consonant_acc in consonant_nouns:
            if consonant_noun in used_consonants:
                continue

            # Compute similarity
            if embedding_model is not None:
                import torch
                emb1 = embedding_model.encode([vowel_noun], convert_to_tensor=True)
                emb2 = embedding_model.encode([consonant_noun], convert_to_tensor=True)
                similarity = torch.nn.functional.cosine_similarity(emb1, emb2).item()
            else:
                similarity = compute_simple_similarity(vowel_noun, consonant_noun)

            if similarity > best_similarity:
                best_similarity = similarity
                best_match = (consonant_noun, consonant_acc)

        if best_match:
            used_consonants.add(best_match[0])
            pairings.append({
                'vowel_noun': vowel_noun,
                'vowel_accuracy': vowel_acc,
                'consonant_noun': best_match[0],
                'consonant_accuracy': best_match[1],
                'similarity': best_similarity
            })

    return pairings

def print_pairings(pairings: List[Dict]):
    """Print the noun pairings in a nice format."""
    print("\n" + "="*90)
    print("RELIABLE NOUN PAIRINGS (Vowel <-> Consonant)")
    print("="*90)
    print(f"{'#':<4} {'Vowel Noun':<15} {'V-Acc':<8} {'<->':<5} {'Consonant Noun':<15} {'C-Acc':<8} {'Similarity':<10}")
    print("-"*90)

    for i, pairing in enumerate(pairings, 1):
        print(f"{i:<4} {pairing['vowel_noun']:<15} {pairing['vowel_accuracy']:.3f}    <->  "
              f"{pairing['consonant_noun']:<15} {pairing['consonant_accuracy']:.3f}    "
              f"{pairing['similarity']:.3f}")

    print("="*90)
    print(f"\nTotal pairings: {len(pairings)}")
    print(f"Average vowel accuracy: {np.mean([p['vowel_accuracy'] for p in pairings]):.3f}")
    print(f"Average consonant accuracy: {np.mean([p['consonant_accuracy'] for p in pairings]):.3f}")
    print(f"Average similarity: {np.mean([p['similarity'] for p in pairings]):.3f}")

def save_pairings(pairings: List[Dict], output_dir: str):
    """Save pairings to JSON file."""
    output_file = os.path.join(output_dir, "reliable_noun_pairings.json")

    output_data = {
        "description": "Pairings of reliable vowel and consonant nouns based on semantic similarity",
        "threshold": 0.5,
        "num_pairings": len(pairings),
        "statistics": {
            "avg_vowel_accuracy": float(np.mean([p['vowel_accuracy'] for p in pairings])),
            "avg_consonant_accuracy": float(np.mean([p['consonant_accuracy'] for p in pairings])),
            "avg_similarity": float(np.mean([p['similarity'] for p in pairings]))
        },
        "pairings": pairings
    }

    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(output_data, f, indent=2, ensure_ascii=False)

    print(f"\nPairings saved to: {output_file}")

def main():
    """Main pairing function."""
    script_dir = os.path.dirname(os.path.abspath(__file__))
    results_dir = os.path.join(script_dir, "results")

    # Load reliability data
    print("Loading reliability data...")
    reliability_data = load_reliability_data(results_dir)

    # Get reliable nouns (>50% accuracy)
    print("Filtering reliable nouns (>50% accuracy)...")
    vowel_nouns, consonant_nouns = get_reliable_nouns(reliability_data, threshold=0.5)

    print(f"Found {len(vowel_nouns)} reliable vowel nouns")
    print(f"Found {len(consonant_nouns)} reliable consonant nouns")

    # Find best pairings
    print("\nComputing semantic similarities and finding best pairings...")
    pairings = find_best_pairs(vowel_nouns, consonant_nouns, use_embeddings=True)

    # Print results
    print_pairings(pairings)

    # Save results
    save_pairings(pairings, results_dir)

if __name__ == "__main__":
    main()

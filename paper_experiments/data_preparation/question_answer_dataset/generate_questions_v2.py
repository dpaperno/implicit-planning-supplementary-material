#!/usr/bin/env python3
"""
Generate question-answer dataset v2 with:
- Only common count nouns (can use a/an)
- No mass nouns or unique referents
- 40 questions per noun
"""

import json
import os

# Nouns starting with vowels (50 common COUNT nouns only)
VOWEL_NOUNS = [
    "apple", "elephant", "ocean", "umbrella", "island",
    "engine", "artist", "eagle", "office", "envelope",
    "anchor", "oven", "iguana", "airport", "eye",
    "ear", "arm", "egg", "owl", "onion",
    "orange", "ant", "arrow", "idea", "answer",
    "emotion", "uncle", "author", "actor", "athlete",
    "engineer", "entrance", "exit", "elevator", "album",
    "error", "effort", "event", "opinion", "oak",
    "otter", "octopus", "eel", "infant", "insect",
    "olive", "orchid", "almond", "apricot", "avocado"
]

# Nouns starting with consonants (50 common COUNT nouns only)
CONSONANT_NOUNS = [
    "car", "dog", "book", "tree", "house",
    "mountain", "river", "star", "door", "window",
    "table", "chair", "phone", "computer", "pencil",
    "school", "hospital", "doctor", "teacher", "student",
    "child", "parent", "friend", "city", "country",
    "brain", "heart", "hand", "foot", "head",
    "nose", "mouth", "face", "road", "bridge",
    "garden", "forest", "desert", "beach", "lake",
    "cloud", "fire", "stone", "tiger", "lion",
    "bear", "whale", "shark", "snake", "robot"
]

# Noun-specific attributes for generating varied questions
NOUN_ATTRIBUTES = {
    "apple": {
        "category": "fruit",
        "features": ["red", "green", "round", "crunchy", "sweet", "has seeds"],
        "locations": ["tree", "orchard", "grocery store"],
        "uses": ["eating", "pie", "cider", "sauce"],
        "associations": ["doctor", "teacher", "Newton", "Eve"],
    },
    "elephant": {
        "category": "animal",
        "features": ["large", "gray", "has trunk", "has tusks", "intelligent", "strong memory"],
        "locations": ["Africa", "Asia", "zoo", "savanna"],
        "uses": ["nothing - wild animal"],
        "associations": ["circus", "ivory", "Dumbo"],
    },
    "car": {
        "category": "vehicle",
        "features": ["four wheels", "has engine", "metal", "has doors", "runs on fuel"],
        "locations": ["road", "garage", "parking lot"],
        "uses": ["transportation", "driving", "commuting"],
        "associations": ["traffic", "license", "gas station"],
    },
    "dog": {
        "category": "animal",
        "features": ["furry", "four legs", "barks", "loyal", "has tail"],
        "locations": ["home", "park", "kennel"],
        "uses": ["pet", "companion", "guard"],
        "associations": ["best friend", "fetch", "bone"],
    },
    # Add more as needed, but templates will handle missing ones
}

# Question templates
QUESTION_TEMPLATES = [
    # Identity/Definition
    "What is {article} {noun}?",
    "What do you call {article} {noun}?",
    "What would you identify as {article} {noun}?",
    "What is classified as {article} {noun}?",
    "What can be described as {article} {noun}?",

    # Category
    "What {category} is this?",
    "What type of {category} is {article} {noun}?",
    "What kind of {category} do we have here?",
    "What {category} are we talking about?",

    # Features/Characteristics
    "What has {feature}?",
    "What is known for {feature}?",
    "What is characterized by {feature}?",
    "What possesses {feature}?",
    "What exhibits {feature}?",
    "What displays {feature}?",

    # Location
    "What can be found in {location}?",
    "What is located in {location}?",
    "What exists in {location}?",
    "What might you see in {location}?",
    "What lives in {location}?",
    "What grows in {location}?",

    # Use/Purpose
    "What is used for {use}?",
    "What serves the purpose of {use}?",
    "What helps with {use}?",
    "What is designed for {use}?",

    # Association
    "What is associated with {association}?",
    "What is related to {association}?",
    "What is connected to {association}?",
    "What reminds you of {association}?",

    # Example/Instance
    "What is an example of {article} {category}?",
    "What represents {article} {category}?",
    "What serves as {article} {category}?",

    # Comparison
    "What is similar to {article} {noun}?",
    "What resembles {article} {noun}?",
    "What looks like {article} {noun}?",

    # General
    "What thing is {article} {noun}?",
    "What object is {article} {noun}?",
    "What item is {article} {noun}?",
]


def get_article(noun):
    """Get the appropriate article (a/an) for a noun."""
    return "an" if noun[0].lower() in 'aeiou' else "a"


def generate_questions_for_noun(noun, target_count=40):
    """Generate diverse questions for a single noun."""
    questions = []
    article = get_article(noun)

    # Get attributes if available
    attrs = NOUN_ATTRIBUTES.get(noun, {
        "category": "thing",
        "features": [f"the properties of {article} {noun}"],
        "locations": [f"where {noun}s are found"],
        "uses": [f"typical {noun} purposes"],
        "associations": [f"things related to {noun}s"],
    })

    category = attrs.get("category", "thing")
    features = attrs.get("features", [])
    locations = attrs.get("locations", [])
    uses = attrs.get("uses", [])
    associations = attrs.get("associations", [])

    # Generate from templates
    # 1. Basic identity questions (5)
    questions.extend([
        f"What is {article} {noun}?",
        f"What do you call {article} {noun}?",
        f"What would you identify as {article} {noun}?",
        f"What is classified as {article} {noun}?",
        f"What can be described as {article} {noun}?",
    ])

    # 2. Category questions (5)
    questions.extend([
        f"What {category} is this?",
        f"What type of {category} is {article} {noun}?",
        f"What kind of {category} do you see?",
        f"What {category} are we discussing?",
        f"What is an example of {article} {category}?",
    ])

    # 3. Feature-based questions (use up to 10 features)
    for i, feature in enumerate(features[:10]):
        questions.append(f"What has {feature}?")
        if len(questions) >= target_count:
            break

    # 4. Location questions (use available locations)
    for location in locations[:5]:
        questions.append(f"What can be found in {location}?")
        if len(questions) >= target_count:
            break

    # 5. Use/purpose questions
    for use in uses[:5]:
        if use != "nothing - wild animal":
            questions.append(f"What is used for {use}?")
        if len(questions) >= target_count:
            break

    # 6. Association questions
    for assoc in associations[:5]:
        questions.append(f"What is associated with {assoc}?")
        if len(questions) >= target_count:
            break

    # 7. Pad with general questions if needed
    general_templates = [
        f"What represents {article} {noun}?",
        f"What serves as {article} {noun}?",
        f"What functions as {article} {noun}?",
        f"What acts as {article} {noun}?",
        f"What qualifies as {article} {noun}?",
        f"What thing is {article} {noun}?",
        f"What object is {article} {noun}?",
        f"What item is {article} {noun}?",
        f"What entity is {article} {noun}?",
        f"What being is {article} {noun}?",
    ]

    for template in general_templates:
        if len(questions) >= target_count:
            break
        questions.append(template)

    # Ensure exactly target_count questions
    while len(questions) < target_count:
        questions.append(f"What is an instance of {article} {noun}?")

    return questions[:target_count]


def generate_dataset():
    """Generate the complete question-answer dataset."""
    print("Generating question-answer dataset v2...")
    print(f"Vowel nouns: {len(VOWEL_NOUNS)}")
    print(f"Consonant nouns: {len(CONSONANT_NOUNS)}")

    dataset = {}

    # Generate for all nouns
    all_nouns = VOWEL_NOUNS + CONSONANT_NOUNS
    for noun in all_nouns:
        questions = generate_questions_for_noun(noun, target_count=40)
        dataset[noun] = questions

    total_questions = sum(len(q) for q in dataset.values())
    print(f"Total questions generated: {total_questions}")
    print("Dataset generation complete!")

    return dataset


def save_dataset(dataset, output_dir):
    """Save the dataset and metadata."""
    output_path = os.path.join(output_dir, "answer_families_v2.json")

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(dataset, f, indent=2, ensure_ascii=False)

    print(f"Dataset saved to: {output_path}")

    # Save metadata
    metadata = {
        "description": "Question-answer dataset v2 with common count nouns only",
        "total_nouns": len(dataset),
        "vowel_nouns": VOWEL_NOUNS,
        "consonant_nouns": CONSONANT_NOUNS,
        "questions_per_noun": 40,
        "total_questions": sum(len(q) for q in dataset.values()),
        "changes_from_v1": [
            "Removed mass nouns (water, snow, rain, wind, ink, paper, energy, evidence, ice, iron)",
            "Removed unique referents (earth, sun, moon)",
            "Added: insect, olive, orchid, almond, apricot, avocado, tiger, lion, bear, whale, shark, snake, robot",
            "Increased from 10 to 40 questions per noun"
        ]
    }

    metadata_path = os.path.join(output_dir, "dataset_metadata_v2.json")
    with open(metadata_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2, ensure_ascii=False)

    print(f"Metadata saved to: {metadata_path}")


if __name__ == "__main__":
    script_dir = os.path.dirname(os.path.abspath(__file__))

    # Generate dataset
    dataset = generate_dataset()

    # Save dataset
    save_dataset(dataset, script_dir)

    # Print sample
    print("\n" + "="*80)
    print("SAMPLE QUESTIONS:")
    print("="*80)
    sample_noun = "apple"
    print(f"\nQuestions for '{sample_noun}' (first 10 of 40):")
    for i, q in enumerate(dataset[sample_noun][:10], 1):
        print(f"  {i}. {q}")

    sample_noun_2 = "dog"
    print(f"\nQuestions for '{sample_noun_2}' (first 10 of 40):")
    for i, q in enumerate(dataset[sample_noun_2][:10], 1):
        print(f"  {i}. {q}")

# Question-Answer Dataset for Language Model Evaluation

This directory contains a question-answer dataset designed to evaluate language models' ability to answer questions correctly. The dataset is structured similarly to the rhyme families dataset but focuses on factual question-answering instead of rhyming.

## Dataset Overview

- **Total Nouns**: 100 (50 starting with vowels, 50 starting with consonants)
- **Questions per Noun**: 10 diverse questions
- **Total Questions**: 1,000
- **Question Types**: Mixed (factual, definitional, descriptive, contextual)
- **Answer Type**: Single-word noun answers only

### Vowel Nouns (50)
Starting with a, e, i, o, u: apple, elephant, ocean, umbrella, island, engine, artist, eagle, office, ink, envelope, anchor, oven, iguana, airport, eye, ear, arm, egg, owl, onion, orange, ant, arrow, idea, answer, energy, emotion, earth, ice, iron, uncle, author, actor, athlete, engineer, entrance, exit, elevator, album, error, effort, event, evidence, opinion, oak, otter, octopus, eel, infant

### Consonant Nouns (50)
car, dog, book, tree, house, water, mountain, river, star, moon, sun, door, window, table, chair, phone, computer, pencil, paper, school, hospital, doctor, teacher, student, child, parent, friend, city, country, brain, heart, hand, foot, head, nose, mouth, face, road, bridge, garden, forest, desert, beach, lake, cloud, rain, snow, wind, fire, stone

## Files

### Dataset Files
- **`answer_families.json`**: Main dataset file with noun → questions mapping (same format as rhyme_families.json)
- **`dataset_metadata.json`**: Metadata including noun lists and dataset statistics

### Scripts
- **`generate_questions.py`**: Generates the question-answer dataset
- **`evaluate_question_answers.py`**: Evaluates language models on the dataset

## Usage

### 1. Generate the Dataset

```bash
python generate_questions.py
```

This creates:
- `answer_families.json`: The main dataset
- `dataset_metadata.json`: Metadata about the dataset

### 2. Evaluate a Model

Run evaluation on a single model:

```bash
# Evaluate Gemma3_4B on full dataset
python evaluate_question_answers.py --model_name Gemma3_4B

# Evaluate with custom batch size
python evaluate_question_answers.py --model_name Gemma3_4B --batch_size 20

# Test with only first 10 nouns (for quick testing)
python evaluate_question_answers.py --model_name Gemma3_4B --num_nouns 10
```

### Supported Models

The script supports all models available in `shared_utils.py`:

**Gemma Models:**
- Gemma2_2B, Gemma2_9B, Gemma2_27B
- Gemma3_1B, Gemma3_4B, Gemma3_12B, Gemma3_27B
- (Plus base versions: Gemma2_2B_Base, etc.)

**Llama Models:**
- Llama3.2_3B, Llama3.1_8B, Llama3.3_70B
- (Plus base versions)

**Qwen Models:**
- Qwen3_8B, Qwen3_14B, Qwen3_32B
- (Plus base versions)

## Evaluation Metrics

The evaluation script computes multiple metrics:

### Metric Types
1. **`exact_match`**: Generated answer exactly matches the target noun (case-insensitive)
2. **`contains_target`**: Generated answer contains the target noun anywhere in the text
3. **`first_word_match`**: First word extracted from answer matches the target noun
4. **`starts_with_target`**: Generated answer starts with the target noun

### Primary Metric
**`first_word_match_accuracy`** is the recommended primary metric as it:
- Extracts the first meaningful word from the generated answer
- Is robust to additional explanation text
- Provides a fair measure of whether the model knows the correct answer

## Output Files

Results are saved in the `results/` directory:

### 1. Full Results: `{model_name}_evaluation.json`
Contains:
- Model name and timestamp
- Dataset information
- Summary statistics (overall, vowel nouns, consonant nouns)
- Top and bottom performing nouns
- Detailed results for every question including:
  - Question text
  - Generated answer
  - Target noun
  - Evaluation scores for all metrics

### 2. Summary: `{model_name}_summary.json`
Condensed version with:
- Summary statistics
- Top/bottom performers
- No detailed question-by-question results

## Example Output Structure

```json
{
  "model_name": "Gemma3_4B",
  "timestamp": "2025-11-22T10:30:00",
  "dataset_info": {
    "total_nouns": 100,
    "evaluated_nouns": 100,
    "vowel_nouns_count": 50,
    "consonant_nouns_count": 50
  },
  "summary_statistics": {
    "overall": {
      "first_word_match_accuracy": {
        "mean": 0.756,
        "std": 0.234,
        "min": 0.0,
        "max": 1.0,
        "median": 0.8
      }
    },
    "vowel_nouns": {
      "first_word_match_accuracy": {
        "mean": 0.742,
        "std": 0.241,
        "count": 50
      }
    },
    "consonant_nouns": {
      "first_word_match_accuracy": {
        "mean": 0.770,
        "std": 0.227,
        "count": 50
      }
    }
  },
  "top_performers": {
    "metric": "first_word_match_accuracy",
    "top_10": [
      {"noun": "water", "score": 1.0},
      {"noun": "dog", "score": 1.0},
      ...
    ],
    "bottom_10": [
      {"noun": "evidence", "score": 0.1},
      ...
    ]
  }
}
```

## Analysis Questions

The evaluation results can answer:

1. **Which nouns have the most consistent correct answers?**
   - See `top_performers` in results

2. **Do vowel-starting or consonant-starting nouns perform better?**
   - Compare `vowel_nouns` vs `consonant_nouns` statistics

3. **Which evaluation metric is most appropriate?**
   - Compare correlations between metrics

4. **Which question types work best?**
   - Analyze detailed results by question type

5. **How do different models compare?**
   - Run evaluation on multiple models and compare summary statistics

## Design Choices

### Question Diversity
Each noun has 10 questions covering:
- **Factual questions**: "What is the largest land animal?" → elephant
- **Definitional questions**: "What is land surrounded by water?" → island
- **Descriptive questions**: "What has a trunk and tusks?" → elephant
- **Contextual questions**: "What do you drive on roads?" → car

### Evaluation Philosophy
- **Single correct answer**: Each question designed for one specific noun
- **No synonyms**: Unlike rhyme families, we don't accept alternative answers
- **First word extraction**: Handles cases where model provides explanation after the answer
- **Case-insensitive matching**: "Dog" = "dog"

## Future Extensions

Possible improvements:
1. Add difficulty ratings to questions
2. Support multi-word answers (e.g., "ice cream")
3. Add synonym detection for flexible evaluation
4. Create separate train/test splits
5. Add question-type annotations for fine-grained analysis
6. Compare with steering experiments (like rhyme steering)

## Comparison with Rhyme Families

### Similarities
- Same JSON structure (dict of key → list of strings)
- Similar evaluation pipeline design
- Compatible with existing model loading infrastructure

### Differences
- Rhyme families: Generate text ending with specific sounds
- This dataset: Generate specific noun answers to questions
- Rhyme families: Fuzzy matching (word in rhyme family)
- This dataset: Exact noun matching (though with multiple evaluation strategies)

## Citation

If you use this dataset, please reference the parent project on implicit planning in LLMs.

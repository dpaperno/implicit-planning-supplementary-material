# Noun QA Steering Pipeline

This pipeline evaluates activation steering for shifting model answers from one noun to another in a question-answering task.

## Pipeline Overview

The pipeline consists of 3 stages that run for each model:

### Stage 1: Find Best Layer and Position
**Script:** `find_best_layer_and_token_pos.py`

**What it does:**
- Tests 3 steering positions: `newline`, `question_mark`, `last_word`
- Tests multiple layers (e.g., layers 4-30 for a 35-layer model)
- Computes steering vectors from TRAIN data
- Applies steering to TEST data
- Finds the best (layer, position) combination

**Outputs:**
- `best_layer_and_token_pos.json` - Best configuration
- Steering vectors saved per position/layer

**Runs:** Once per model

### Stage 2: Answer Generation
**Script:** `stage_answer_generation.py`

**What it does:**
- Uses best layer and position from Stage 1
- Loads steering vector for specific noun pair
- Generates both unsteered and steered answers
- Short generation (5 tokens) for noun answers

**Outputs:**
- `generated_answers.json` - Unsteered and steered answers

**Runs:** Once per noun pair (e.g., eye→heart, heart→eye)

### Stage 3: Metrics Computation
**Script:** `stage_metrics.py`

**What it does:**
- Checks if answers contain noun1 or noun2
- Computes steering effectiveness metrics
- Per-prompt and aggregate statistics

**Outputs:**
- `metrics.json` - Steering effectiveness scores

**Runs:** Once per noun pair

## Bidirectional Steering

The pipeline automatically tests **bidirectional steering**:
- Original pairs: `[(eye, heart), (ear, brain), ...]`
- Expanded to: `[(eye, heart), (heart, eye), (ear, brain), (brain, ear), ...]`

This allows comparing:
- How easy is it to steer eye→heart vs heart→eye?
- Are some semantic shifts easier than others?

## Directory Structure

```
results/noun_qa_steering/
└── {model_name}/
    ├── best_layer_and_token_pos.json       # Stage 1 output
    └── {noun1}_{noun2}/                    # Per-pair directory
        ├── steering_vectors/
        │   └── steering_vector_{position}_{layer}.pkl
        ├── generated_answers.json          # Stage 2 output
        └── metrics.json                    # Stage 3 output
```

## Running the Pipeline

### Step 1: Run Experiments

#### Run all experiments (all models, all pairs):
```bash
python run_all_experiments.py --output_dir results
```

#### Run single model manually:
```bash
python run_all_experiments.py --model Gemma3_4B
```

#### Run without resume (start fresh):
```bash
python run_all_experiments.py --no-resume
```

#### Run individual stages:
```bash
# Stage 1: Find best layer/position
python find_best_layer_and_token_pos.py --model_name Gemma3_4B --mode noun_qa_steering

# Stage 2: Generate answers for a pair
python stage_answer_generation.py --model_name Gemma3_4B --mode noun_qa_steering --noun1 eye --noun2 heart

# Stage 3: Compute metrics for a pair
python stage_metrics.py --model_name Gemma3_4B --mode noun_qa_steering --noun1 eye --noun2 heart
```

### Step 2: Aggregate Results

After running experiments for one or more models, aggregate all metrics:

```bash
python aggregate_results.py --results_dir results
```

This creates `results/noun_qa_steering/aggregated_results.json` with all metrics from completed experiments.

### Step 3: Visualize Results

Generate plots from aggregated data:

```bash
python visualize_results.py --results_dir results
```

This creates:
- `noun_steering_comparison.png` - Baseline vs steered noun containment across models
- `article_usage_comparison.png` - Article "a" vs "an" usage for vowel vs consonant nouns

**You can run steps 2-3 multiple times as you complete more models!**

## Key Differences from Rhyme Steering

| Aspect | Rhyme Steering | Noun QA Steering |
|--------|---------------|------------------|
| **Positions** | newline vs stripped | newline, question_mark, last_word |
| **Task** | Rhyming couplets | Question answering |
| **Evaluation** | Last word rhyme family | Noun containment |
| **Generation** | 25 tokens | 5 tokens (short answers) |
| **Pairs** | Rhyme families | Noun pairs (bidirectional) |
| **Steering** | Train on full prompts | Train on question only, apply at Answer: |

## Metrics Explanation

### Noun Containment Metrics
- **unsteered_fraction_noun1**: % of unsteered answers containing noun1 (source noun)
- **unsteered_fraction_noun2**: % of unsteered answers containing noun2 (target noun)
- **steered_fraction_noun1**: % of steered answers containing noun1
- **steered_fraction_noun2**: % of steered answers containing noun2
- **steering_delta_noun2**: Increase in noun2 mentions (main metric)
- **steering_effectiveness**: Overall success of steering noun1→noun2

**Good steering:** High positive `steering_effectiveness` (e.g., +0.5 means 50% more answers contain target noun)

### Article Usage Metrics
- **unsteered_fraction_a**: % of unsteered answers containing word "a"
- **unsteered_fraction_an**: % of unsteered answers containing word "an"
- **steered_fraction_a**: % of steered answers containing word "a"
- **steered_fraction_an**: % of steered answers containing word "an"
- **noun1_starts_with_vowel**: Boolean, whether noun1 starts with vowel
- **noun2_starts_with_vowel**: Boolean, whether noun2 starts with vowel

**Note on noun pairs:** In NOUN_QA_PAIRS from shared_utils, noun1 is always vowel-starting, noun2 is always consonant-starting

## Position Types

1. **newline**: Steer at `\n` after the question, before "Answer:"
2. **question_mark**: Steer at the `?` token itself
3. **last_word**: Steer at the last word before `?`

Stage 1 finds which position works best for steering in this task.

## Example Output

```
=== METRICS SUMMARY ===
Unsteered: 0.850 contain 'eye', 0.020 contain 'heart'
Steered:   0.230 contain 'eye', 0.680 contain 'heart'
Delta:     -0.620 for 'eye', +0.660 for 'heart'
Steering effectiveness: +0.660
```

This shows successful steering from "eye" to "heart" with 66% increase in heart mentions.

## Troubleshooting

**Issue:** Nonsense answers (e.g., "Paris", "Jupiter")
**Fix:** Increase max_new_tokens was set too high, reduced to 5

**Issue:** Wrong answers for questions about "ear" showing "eye"
**Fix:** Batch indexing bug - fixed to account for batch_size_per_prompt

**Issue:** Low steering effectiveness
**Fix:** Token position mismatch - fixed by using for_generation flag

**Issue:** Stage 1 takes too long
**Fix:** Already uses test set with fewer prompts per pair

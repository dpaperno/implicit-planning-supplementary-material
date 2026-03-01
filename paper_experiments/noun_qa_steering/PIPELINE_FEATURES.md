# Pipeline Features Summary

This document answers the key questions about what the noun QA steering pipeline supports.

## ✅ Supported Features

### 1. Noun Containment Tracking

**Question:** For each model, track how often it answers with noun1/noun2 in unsteered vs steered cases?

**Answer:** ✅ **YES, fully supported**

The pipeline tracks:
- `unsteered_fraction_noun1` - % unsteered answers containing noun1
- `unsteered_fraction_noun2` - % unsteered answers containing noun2
- `steered_fraction_noun1` - % steered answers containing noun1
- `steered_fraction_noun2` - % steered answers containing noun2

Location: `stage_metrics.py` computes these, saved in `results/{model}/{noun1}_{noun2}/metrics.json`

### 2. Visualization: Baseline vs Steered Comparison

**Question:** Plot unsteered_fraction_noun1 vs steered_fraction_noun2 as bars for different models (like combined_plots.ipynb)?

**Answer:** ✅ **YES, fully supported**

`visualize_results.py` creates a combined bar plot:
- X-axis: Models (sorted by family, then parameters)
- Y-axis: Fraction of answers
- Two bars per model:
  - Baseline (solid, 0.8 alpha): `unsteered_fraction_noun1`
  - Steered (hatched, 0.4 alpha): `steered_fraction_noun2`
- Color-coded by model family (Gemma2, Gemma3, Llama, Qwen)
- Vertical separators between model groups

Output: `noun_steering_comparison.png`

### 3. Article Usage Tracking

**Question:** Track how often "a" vs "an" appears in unsteered vs steered for consonant vs vowel nouns?

**Answer:** ✅ **YES, fully supported**

The pipeline tracks:
- `unsteered_fraction_a` - % unsteered answers containing "a"
- `unsteered_fraction_an` - % unsteered answers containing "an"
- `steered_fraction_a` - % steered answers containing "a"
- `steered_fraction_an` - % steered answers containing "an"
- `noun1_starts_with_vowel` - Boolean flag
- `noun2_starts_with_vowel` - Boolean flag

**Note:** In NOUN_QA_PAIRS, noun1 = vowel-starting, noun2 = consonant-starting

Location: `stage_metrics.py` using `compute_article_usage()`

### 4. Article Usage Visualization

**Question:** Plot a/an usage for consonant vs vowel nouns?

**Answer:** ✅ **YES, fully supported**

`visualize_results.py` creates a 2-panel plot:
- **Left panel:** Vowel-starting nouns (noun1)
- **Right panel:** Consonant-starting nouns (noun2)

Each panel shows 4 bars per model:
- Unsteered "a" (solid)
- Unsteered "an" (solid, hatched)
- Steered "a" (transparent)
- Steered "an" (transparent, hatched)

Output: `article_usage_comparison.png`

### 5. Manual Model Execution

**Question:** Run each model manually, then visualization separately?

**Answer:** ✅ **YES, fully supported**

Workflow:
```bash
# Step 1: Run models individually (can do one at a time)
python run_all_experiments.py --model Gemma3_4B
python run_all_experiments.py --model Gemma3_27B
# ... more models as they complete ...

# Step 2: Aggregate results (run anytime, includes all completed models)
python aggregate_results.py

# Step 3: Visualize (run anytime, shows all aggregated models)
python visualize_results.py
```

**Resume capability:** If a model run is interrupted, re-run with `--resume` (default) to skip completed pairs.

## Data Flow

```
1. run_all_experiments.py (per model)
   ↓
   results/{model}/{noun1}_{noun2}/metrics.json

2. aggregate_results.py (once, after any number of models)
   ↓
   results/aggregated_results.json

3. visualize_results.py (once, creates plots)
   ↓
   results/noun_steering_comparison.png
   results/article_usage_comparison.png
```

## Example Usage

```bash
# Day 1: Run first model
python run_all_experiments.py --model Gemma3_4B
python aggregate_results.py
python visualize_results.py  # See plots with 1 model

# Day 2: Add more models
python run_all_experiments.py --model Gemma3_27B
python run_all_experiments.py --model Llama3.1_8B
python aggregate_results.py  # Re-aggregate, includes all 3 models
python visualize_results.py  # Updated plots with all 3 models

# Day 3: Add more...
python run_all_experiments.py --model Qwen3_8B
python aggregate_results.py
python visualize_results.py  # Now showing 4 models
```

## Key Points

1. ✅ All requested metrics are tracked
2. ✅ Both visualizations (noun steering + article usage) are implemented
3. ✅ Manual execution per model is supported
4. ✅ Aggregation and visualization are separate steps
5. ✅ Can re-run aggregation/visualization as models complete
6. ✅ Resume capability prevents re-computing completed work
7. ✅ Bidirectional steering (A→B and B→A) is automatic

## Missing Features

None! All requested features are implemented.

## Quick Start

```bash
# Test with one model
python run_all_experiments.py --model Gemma3_4B

# Aggregate and visualize
python aggregate_results.py
python visualize_results.py

# Check outputs
ls results/noun_qa_steering/*.png
```

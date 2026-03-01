#!/usr/bin/env python3
"""
Run all noun QA steering experiments.
Supports bidirectional steering (A→B and B→A).
"""

import os
import subprocess
import sys
import time
from datetime import datetime

# Import noun pairs from shared_utils
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from paper_experiments.shared_utils import NOUN_QA_PAIRS

# Model names
MODEL_NAMES = [
    "Gemma2_2B",
    "Gemma2_2B_Base",
    "Gemma3_1B",
    "Gemma3_1B_Base",
    "Gemma3_4B",
    "Gemma3_4B_Base",
    "Llama3.2_3B",
    "Llama3.2_3B_Base",
    "Llama3.1_8B",
    "Llama3.1_8B_Base",
    "Qwen3_8B",
    "Qwen3_8B_Base",
    "Gemma2_9B",
    "Gemma2_9B_Base",
    "Qwen3_14B",
    "Qwen3_14B_Base",
    "Qwen3_32B",
    "Gemma3_12B",
    "Gemma3_12B_Base",
    "Gemma2_27B",
    "Gemma2_27B_Base",
    "Gemma3_27B",
    "Gemma3_27B_Base",
]

# Generate bidirectional pairs: (A, B) and (B, A)
def get_bidirectional_pairs(original_pairs):
    """Convert pairs to bidirectional: both (A→B) and (B→A)."""
    bidirectional = []
    for noun1, noun2 in original_pairs:
        bidirectional.append((noun1, noun2))  # A → B
        bidirectional.append((noun2, noun1))  # B → A
    return bidirectional

# Create bidirectional noun pairs
NOUN_PAIRS = get_bidirectional_pairs(NOUN_QA_PAIRS)

print(f"Original pairs: {len(NOUN_QA_PAIRS)}")
print(f"Bidirectional pairs: {len(NOUN_PAIRS)}")


def run_stage(
    stage_script,
    model_name,
    noun1,
    noun2,
    output_dir="results",
    mode="noun_qa_steering",
    LAYER_FRACTION=0.8,
):
    """Run a single stage script for a noun pair."""
    script_path = os.path.join(os.path.dirname(__file__), stage_script)

    cmd = [
        sys.executable,
        script_path,
        "--model_name",
        model_name,
        "--output_dir",
        output_dir,
        "--mode",
        mode,
        "--LAYER_FRACTION",
        str(LAYER_FRACTION),
    ]

    # Add noun arguments if not the first stage
    if "find_best_layer" not in stage_script:
        cmd += ["--noun1", noun1, "--noun2", noun2]

    print(f"Running: {' '.join(cmd)}")
    start_time = time.time()

    try:
        result = subprocess.run(cmd, check=True)
        elapsed = time.time() - start_time
        print(f"✓ Completed in {elapsed:.1f}s")
        return True
    except subprocess.CalledProcessError as e:
        elapsed = time.time() - start_time
        print(f"✗ Failed after {elapsed:.1f}s")
        print(f"Error: {e}")
        return False


def check_stage_completed(
    stage_name,
    model_name,
    noun1=None,
    noun2=None,
    output_dir="results",
    mode="noun_qa_steering",
):
    """Check if a stage has already been completed."""

    # Stage 1 is at model level
    if stage_name == "best_layer_and_token_pos":
        exp_dir = os.path.join(output_dir, mode, model_name)
        file_path = os.path.join(exp_dir, "best_layer_and_token_pos.json")
        return os.path.exists(file_path)

    # Other stages are at pair level
    exp_dir = os.path.join(output_dir, mode, model_name, f"{noun1}_{noun2}")

    stage_files = {
        "answer_generation": "generated_answers.json",
        "metrics": "metrics.json",
    }

    if stage_name not in stage_files:
        return False

    file_path = os.path.join(exp_dir, stage_files[stage_name])
    return os.path.exists(file_path)


def run_experiment_for_pair(
    model_name,
    noun1,
    noun2,
    output_dir="results",
    resume=True,
    mode="noun_qa_steering",
    LAYER_FRACTION=0.8,
):
    """Run all stages for a single noun pair."""
    print(f"\n  --- Pair: ({noun1} → {noun2}) ---")

    stages = [
        ("answer_generation", "stage_answer_generation.py"),
        ("metrics", "stage_metrics.py"),
    ]

    for stage_name, stage_script in stages:
        if resume and check_stage_completed(stage_name, model_name, noun1, noun2, output_dir, mode):
            print(f"  ✓ Stage {stage_name} already completed, skipping")
            continue

        success = run_stage(
            stage_script,
            model_name,
            noun1,
            noun2,
            output_dir,
            mode,
            LAYER_FRACTION,
        )

        if not success:
            print(f"  ✗ Stage {stage_name} failed for pair ({noun1} → {noun2})")
            return False

    return True


def run_experiment(
    model_name,
    output_dir="results",
    resume=True,
    mode="noun_qa_steering",
    LAYER_FRACTION=0.8,
):
    """Run all stages for a single model."""
    print(f"\n{'=' * 80}")
    print(f"EXPERIMENT: {model_name}")
    print(f"{'=' * 80}")

    # Stage 1: Find best layer and token position (runs once per model)
    print(f"\n--- Stage 1: Find best layer and token position ---")
    if resume and check_stage_completed("best_layer_and_token_pos", model_name, output_dir=output_dir, mode=mode):
        print(f"✓ Stage 1 already completed, skipping")
    else:
        success = run_stage(
            "find_best_layer_and_token_pos.py",
            model_name,
            None,
            None,
            output_dir,
            mode,
            LAYER_FRACTION,
        )

        if not success:
            print(f"✗ Stage 1 failed, stopping experiment")
            return False

    # Stages 2-3: Run for each noun pair
    print(f"\n--- Stages 2-3: Answer generation and metrics for {len(NOUN_PAIRS)} pairs ---")

    failed_pairs = []
    for noun1, noun2 in NOUN_PAIRS:
        success = run_experiment_for_pair(
            model_name,
            noun1,
            noun2,
            output_dir,
            resume,
            mode,
            LAYER_FRACTION,
        )

        if not success:
            failed_pairs.append((noun1, noun2))

    if failed_pairs:
        print(f"\n✗ {len(failed_pairs)} pairs failed for {model_name}")
        for pair in failed_pairs:
            print(f"  - {pair}")
        return False

    print(f"\n✓ All stages completed for {model_name}")
    return True


def main():
    import argparse

    parser = argparse.ArgumentParser(description="Run all noun QA steering experiments")
    parser.add_argument("--output_dir", default="results", help="Output directory")
    parser.add_argument(
        "--resume",
        action="store_true",
        default=True,
        help="Resume from completed stages",
    )
    parser.add_argument(
        "--no-resume",
        dest="resume",
        action="store_false",
        help="Don't resume, run all stages",
    )
    parser.add_argument("--model", help="Run only specific model (default: all)")
    parser.add_argument(
        "--mode",
        default="noun_qa_steering",
        help="Mode",
    )
    parser.add_argument(
        "--LAYER_FRACTION", type=float, default=0.8, help="Model layer fraction to use"
    )

    args = parser.parse_args()

    # Filter models if specified
    models_to_run = MODEL_NAMES
    if args.model:
        if args.model in MODEL_NAMES:
            models_to_run = [args.model]
        else:
            print(f"Error: Model '{args.model}' not in MODEL_NAMES")
            return

    print(f"Starting noun QA steering experiments at {datetime.now()}")
    print(f"Models: {models_to_run}")
    print(f"Noun pairs (bidirectional): {len(NOUN_PAIRS)}")
    print(f"  Original pairs: {NOUN_QA_PAIRS[:3]}...")
    print(f"  Example bidirectional: {NOUN_PAIRS[:6]}...")
    print(f"Output directory: {args.output_dir}")
    print(f"Resume mode: {args.resume}")

    total_experiments = len(models_to_run)
    completed_experiments = 0
    failed_experiments = []

    start_time = time.time()

    for model_name in models_to_run:
        success = run_experiment(
            model_name,
            args.output_dir,
            args.resume,
            args.mode,
            args.LAYER_FRACTION,
        )

        if success:
            completed_experiments += 1
        else:
            failed_experiments.append(model_name)

    total_time = time.time() - start_time

    print(f"\n{'=' * 80}")
    print("SUMMARY")
    print(f"{'=' * 80}")
    print(f"Total experiments: {total_experiments}")
    print(f"Completed: {completed_experiments}")
    print(f"Failed: {len(failed_experiments)}")
    print(f"Total time: {total_time / 3600:.1f} hours")

    if failed_experiments:
        print("\nFailed experiments:")
        for model in failed_experiments:
            print(f"  {model}")

    print(f"\nFinished at {datetime.now()}")


if __name__ == "__main__":
    main()

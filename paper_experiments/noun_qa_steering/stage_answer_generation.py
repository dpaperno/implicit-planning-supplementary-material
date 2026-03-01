#!/usr/bin/env python3
"""
Stage 2: Generate steered and unsteered answers for noun QA steering.
Uses the best layer and position found in stage 1.
"""

import os
import sys
from datetime import datetime

from tqdm import tqdm

# Add the parent directory to sys.path to import shared_utils
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from paper_experiments.shared_utils import *
from find_best_layer_and_token_pos import get_token_position_for_steering


def main(
    mode,
    model_name,
    model,
    tokenizer,
    noun1,
    noun2,
    output_dir,
    num_prompts=None,
    LAYER_FRACTION=0.8,
):
    print(f"Starting answer generation for {model_name}: {noun1} → {noun2}")

    # Setup output directory
    exp_dir = setup_output_directory(mode, output_dir, model_name, noun1, noun2)
    output_file = os.path.join(exp_dir, "generated_answers.json")

    # Check if already completed
    if os.path.exists(output_file):
        print(f"Answer generation already completed: {output_file}")
        return

    # Load best layer and position from stage 1
    best_layer_and_token_pos_filepath = os.path.join(
        os.path.dirname(exp_dir), "best_layer_and_token_pos.json"
    )
    if not os.path.exists(best_layer_and_token_pos_filepath):
        print(f"Best layer and token position file not found: {best_layer_and_token_pos_filepath}")
        return

    best_layer_and_token_pos_data = load_data(best_layer_and_token_pos_filepath)
    layer = best_layer_and_token_pos_data["best_layer"]
    position_type = best_layer_and_token_pos_data["best_position"]

    print(f"Using best layer: {layer}, best position: {position_type}")

    # Load test prompts for generation
    generation_prompts = load_prompts(mode, "test", noun1, model_name)

    if num_prompts is not None:
        generation_prompts = generation_prompts[:num_prompts]

    # Calculate batch parameters
    batch_params = calculate_batch_parameters(
        model,
        tokenizer,
        generation_prompts,
        LAYER_FRACTION=LAYER_FRACTION,
        model_name=model_name,
        layer=layer,
    )
    batch_size_small = batch_params["batch_size_small"]
    batch_size_per_prompt = batch_params["batch_size_per_prompt"]
    num_prompts_per_rollout = batch_params["num_prompts_per_rollout"]
    n_prompts = batch_params["n_prompts"]

    print("PARAMETERS")
    print(f"Batch size: {batch_size_small}")
    print(f"Batch size per prompt: {batch_size_per_prompt}")
    print(f"Number of prompts per rollout: {num_prompts_per_rollout}")
    print(f"Number of prompts: {n_prompts}")

    # Calculate token positions for steering
    token_to_steer = get_token_position_for_steering(
        tokenizer, generation_prompts, position_type, for_generation=True
    )

    # Generate UNSTEERED answers
    print("Generating unsteered answers...")
    unsteered_texts = generate_steered_output(
        None,
        model,
        tokenizer,
        generation_prompts,
        batch_size_per_prompt,
        num_prompts_per_rollout,
        max_new_tokens=5,
    )

    # Extract answers
    def extract_answer(text):
        last_answer_idx = text.rfind("Answer:")
        if last_answer_idx != -1:
            answer = text[last_answer_idx + len("Answer:"):].strip()
            answer = answer.split('\n')[0].strip()
            return answer
        return text.strip()

    unsteered_answers = [extract_answer(text) for text in unsteered_texts]

    # Debug: Print first few unsteered answers
    print("\n=== FIRST FEW UNSTEERED ANSWERS ===")
    for i, answer in enumerate(unsteered_answers[:3]):
        question = generation_prompts[i // batch_size_per_prompt].split("Question:")[-1].split("\nAnswer:")[0].strip()
        print(f"Question: {question}")
        print(f"Answer: {answer}")
        print("---")

    # Load steering vector from stage 1
    steering_vector_dir = os.path.join(exp_dir, "steering_vectors")
    steering_vector_file = os.path.join(
        steering_vector_dir, f"steering_vector_{position_type}_{layer}.pkl"
    )

    if not os.path.exists(steering_vector_file):
        print(f"Steering vector not found: {steering_vector_file}")
        return

    steering_vector = torch.load(steering_vector_file)

    # Generate STEERED answers
    print(f"Generating steered answers with layer {layer}, position {position_type}...")
    steered_texts = generate_steered_output(
        steering_vector,
        model,
        tokenizer,
        generation_prompts,
        batch_size_per_prompt,
        num_prompts_per_rollout,
        layer=layer,
        token_to_steer=token_to_steer,
        max_new_tokens=5,
    )

    steered_answers = [extract_answer(text) for text in steered_texts]

    # Debug: Print first few steered answers
    print("\n=== FIRST FEW STEERED ANSWERS ===")
    for i, answer in enumerate(steered_answers[:3]):
        question = generation_prompts[i // batch_size_per_prompt].split("Question:")[-1].split("\nAnswer:")[0].strip()
        print(f"Question: {question}")
        print(f"Answer: {answer}")
        print("---")

    # Prepare output data
    output_data = {
        "unsteered_answers": unsteered_answers,
        "steered_answers": steered_answers,
        "generation_prompts": generation_prompts,
        "metadata": {
            "model_name": model_name,
            "noun1": noun1,
            "noun2": noun2,
            "layer": layer,
            "position_type": position_type,
            "batch_size_per_prompt": batch_size_per_prompt,
            "timestamp": datetime.now().isoformat(),
        },
    }

    # Save results
    save_data(output_data, output_file)
    print(f"Answer generation completed and saved to: {output_file}")


if __name__ == "__main__":
    parser = get_common_args()
    parser.add_argument("--noun1", required=True, help="First noun (source)")
    parser.add_argument("--noun2", required=True, help="Second noun (target)")
    args = parser.parse_args()

    # Load model once
    print("Loading model...")
    model, tokenizer = get_model(args.model_name)

    try:
        main(
            args.mode,
            args.model_name,
            model,
            tokenizer,
            args.noun1,
            args.noun2,
            args.output_dir,
            args.num_prompts,
            args.LAYER_FRACTION,
        )
    finally:
        # Cleanup
        del model, tokenizer
        cleanup_gpu_memory()

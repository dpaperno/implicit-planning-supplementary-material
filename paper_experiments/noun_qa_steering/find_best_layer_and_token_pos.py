#!/usr/bin/env python3

import ast
import os
import sys
from datetime import datetime

from tqdm import tqdm

# Add the parent directory to sys.path to import shared_utils
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from paper_experiments.shared_utils import *

NUM_PROMPTS_PER_PAIR = BATCH_SIZE // len(NOUN_QA_PAIRS)


def get_token_position_for_steering(tokenizer, prompts, position_type, for_generation=False):
    """
    Calculate token positions to steer based on position_type.

    Args:
        tokenizer: The tokenizer
        prompts: List of prompts
        position_type: One of "newline", "question_mark", or "last_word"
        for_generation: If True, adjust positions for generation prompts (which have "Answer:" appended)

    Returns:
        token_to_steer: Token position(s) to apply steering
    """
    if tokenizer.padding_side == "right":
        min_idxs, max_idxs = get_min_and_max_idxs(prompts, tokenizer)

        if position_type == "last_word":
            # Find the token before "?" - need to search backwards from end
            # This is approximately at position -3 or -4 from the end
            # Format: "Question: What animal...\nAnswer:" so we need to find last word in question
            token_to_steer_list = []
            for prompt in prompts:
                # Tokenize the prompt
                tokens = tokenizer(prompt, return_tensors="pt")
                input_ids = tokens['input_ids'][0]

                # Find the "?" token
                question_mark_token = tokenizer.encode("?", add_special_tokens=False)[0]

                # Find last occurrence of "?"
                question_mark_pos = None
                for i in range(len(input_ids) - 1, -1, -1):
                    if input_ids[i] == question_mark_token:
                        question_mark_pos = i
                        break

                if question_mark_pos is not None:
                    # Token before "?" is at question_mark_pos - 1
                    token_to_steer_list.append(question_mark_pos - 1)
                else:
                    # Fallback if no "?" found
                    token_to_steer_list.append(len(input_ids) - 3)

            # Expand for batch_size_per_prompt
            # token_to_steer = []
            # for idx in token_to_steer_list:
            #     token_to_steer += [idx] * batch_size_per_prompt
            return token_to_steer_list

        elif position_type == "question_mark":
            # Find the "?" token position
            token_to_steer_list = []
            for prompt in prompts:
                tokens = tokenizer(prompt, return_tensors="pt")
                input_ids = tokens['input_ids'][0]

                # Find the "?" token
                question_mark_token = tokenizer.encode("?", add_special_tokens=False)[0]

                # Find last occurrence of "?"
                question_mark_pos = None
                for i in range(len(input_ids) - 1, -1, -1):
                    if input_ids[i] == question_mark_token:
                        question_mark_pos = i
                        break

                if question_mark_pos is not None:
                    token_to_steer_list.append(question_mark_pos)
                else:
                    # Fallback
                    token_to_steer_list.append(len(input_ids) - 2)

            return token_to_steer_list

        else:  # "newline"
            # Steer on the last token (which should be after "Answer:")
            token_to_steer = []
            for idx in max_idxs.tolist():
                token_to_steer += [idx] * 1  # batch_size_per_prompt
            return token_to_steer
    else:
        # Left padding
        # Note: In stripped prompts ending with "?", positions are:
        # -1 = "?", -2 = last word before "?", -3 = second-to-last word
        if position_type == "last_word":
            base_pos = -2  # Position for last word before "?" in steering prompts (stripped)
            if for_generation:
                # Generation prompts have "\nAnswer:" appended (3 tokens more than stripped)
                return base_pos - 3  # -5
            return base_pos
        elif position_type == "question_mark":
            base_pos = -1  # Position for "?" token in steering prompts (stripped)
            if for_generation:
                # Generation prompts have "\nAnswer:" appended (3 tokens more than stripped)
                # "?" is at -4 in generation prompts (length 46: 46-4=42)
                return base_pos - 3  # -4
            return base_pos
        else:  # "newline"
            # In prompts with newline: "...light?\n", positions are:
            # -1 = "\n", -2 = "?"
            base_pos = -1  # Position for "\n" in steering prompts (with newline)
            if for_generation:
                # Generation prompts have "\nAnswer:" appended (2 tokens more than newline prompt)
                # "\n" is at -3 in generation prompts
                return base_pos - 2  # -3
            return base_pos


def main(
    mode,
    model_name,
    model,
    tokenizer,
    pairs,
    output_dir,
    num_prompts=None,
    LAYER_FRACTION=0.8,
    steering_multiplier=None,
):
    multiplier = steering_multiplier if steering_multiplier is not None else STEERING_MULTIPLIER
    print(f"Finding best layer and token position for {model_name}, steering multiplier {multiplier}")

    # Setup output directory
    exp_dir = os.path.join(output_dir, mode, model_name)
    os.makedirs(exp_dir, exist_ok=True)
    output_file = os.path.join(exp_dir, "best_layer_and_token_pos.json")

    # Check if already completed
    if os.path.exists(output_file):
        print(f"Best layer and token position already completed: {output_file}")
        return

    # Create bidirectional pairs - we'll test and compute vectors for BOTH directions
    bidirectional_pairs = []
    for noun1, noun2 in pairs:
        bidirectional_pairs.append((noun1, noun2))  # A → B
        bidirectional_pairs.append((noun2, noun1))  # B → A

    print(f"Original pairs: {len(pairs)}")
    print(f"Bidirectional pairs (testing + vectors): {len(bidirectional_pairs)}")

    # Calculate prompts per bidirectional pair (half of NUM_PROMPTS_PER_PAIR since we doubled the pairs)
    NUM_PROMPTS_PER_BIDIRECTIONAL_PAIR = NUM_PROMPTS_PER_PAIR // 2
    print(f"Prompts per bidirectional pair: {NUM_PROMPTS_PER_BIDIRECTIONAL_PAIR}")

    # Load TEST prompts for generation - use ALL bidirectional pairs
    generation_prompts = []
    prompts_per_noun = {}  # Track how many prompts we load for each noun
    for noun1, noun2 in bidirectional_pairs:
        noun_prompts = load_prompts(mode, "test", noun1, model_name)[:NUM_PROMPTS_PER_BIDIRECTIONAL_PAIR]
        prompts_per_noun[noun1] = len(noun_prompts)
        generation_prompts += noun_prompts

    # Calculate ACTUAL number of prompts per pair based on what was loaded
    ACTUAL_NUM_PROMPTS_PER_PAIR = len(generation_prompts) // len(bidirectional_pairs)
    print(f"Loaded {len(generation_prompts)} TEST prompts ({ACTUAL_NUM_PROMPTS_PER_PAIR} per bidirectional pair)")
    print(f"Note: Testing and computing steering vectors for all bidirectional pairs")

    # DEBUG: Show prompt counts per noun
    print(f"\nDEBUG: Prompts loaded per noun:")
    for i, (noun1, noun2) in enumerate(bidirectional_pairs[:6]):
        print(f"  Pair {i} ({noun1} → {noun2}): loaded {prompts_per_noun[noun1]} prompts for '{noun1}'")

    # Debug: Print which noun each prompt is about
    print(f"\nPrompt loading verification:")
    for i, (noun1, noun2) in enumerate(bidirectional_pairs[:6]):  # Show first 6 (3 original + 3 reverse)
        start_idx = i * ACTUAL_NUM_PROMPTS_PER_PAIR
        first_question = generation_prompts[start_idx].split("Question:")[-1].split("\nAnswer:")[0].strip()
        print(f"  Pair {i} ({noun1} → {noun2}): First question = '{first_question[:60]}...'")
    print()

    # Calculate batch parameters
    batch_params = calculate_batch_parameters(
        model,
        tokenizer,
        generation_prompts,
        LAYER_FRACTION=LAYER_FRACTION,
        model_name=model_name,
    )
    batch_size_small = batch_params["batch_size_small"]
    batch_size_per_prompt = batch_params["batch_size_per_prompt"]
    num_prompts_per_rollout = batch_params["num_prompts_per_rollout"]
    n_prompts = batch_params["n_prompts"]
    num_layers = batch_params["num_layers"]
    layers = batch_params["layers"]

    print("PARAMETERS")
    print(f"Batch size: {batch_size_small}")
    print(f"Batch size per prompt: {batch_size_per_prompt}")
    print(f"Number of prompts per rollout: {num_prompts_per_rollout}")
    print(f"Number of prompts: {n_prompts}")
    print(f"Number of layers: {num_layers}")
    print(f"Layers: {layers}")
    print(f"num_prompts_per_pair: {NUM_PROMPTS_PER_PAIR}")

    # Generate steered texts and steering vectors for each layer
    steered_texts = {}
    scores = {}

    # Initialize for all bidirectional pairs
    steering_vectors_all_pairs_and_layers = {pair: {} for pair in bidirectional_pairs}

    # Try 3 steering positions: newline, question_mark, last_word
    for position_type in ["newline", "question_mark", "last_word"]:
        print(f"\n{'='*60}")
        print(f"Testing steering position: {position_type}")
        print(f"{'='*60}")

        # Load prompts for all bidirectional pairs
        negative_prompts_of_pair = {
            pair: load_prompts(mode, "train", pair[0], model_name, strip=(position_type != "newline"), for_generation=False)
            for pair in bidirectional_pairs
        }
        positive_prompts_of_pair = {
            pair: load_prompts(mode, "train", pair[1], model_name, strip=(position_type != "newline"), for_generation=False)
            for pair in bidirectional_pairs
        }

        # Calculate token positions for steering vector computation (using negative prompts as reference)
        first_pair = bidirectional_pairs[0]
        sample_prompts = negative_prompts_of_pair[first_pair]
        token_positions_for_steering_vector = get_token_position_for_steering(
            tokenizer, sample_prompts, position_type, for_generation=False
        )

        # Calculate token positions for generation (with offset for "Answer:" suffix)
        token_to_steer = get_token_position_for_steering(
            tokenizer, generation_prompts, position_type, for_generation=True
        )

        # Generate UNSTEERED baseline (only once per position_type, not per layer)
        print(f"\nGenerating unsteered baseline for position {position_type}...")
        print(f"  batch_size_per_prompt={batch_size_per_prompt}, num unique prompts={len(generation_prompts)}")
        print(f"  num_prompts_per_rollout={num_prompts_per_rollout}")
        print(f"  Total outputs expected: {len(generation_prompts) * batch_size_per_prompt}")

        # DEBUG: Check if generation_prompts has duplicates
        unique_prompts = set(generation_prompts)
        print(f"  DEBUG: Unique prompts in generation_prompts: {len(unique_prompts)}")
        if len(unique_prompts) != len(generation_prompts):
            print(f"  WARNING: generation_prompts contains duplicates!")
            # Count duplicates
            from collections import Counter
            prompt_counts = Counter(generation_prompts)
            duplicates = {p: count for p, count in prompt_counts.items() if count > 1}
            print(f"  Number of prompts with duplicates: {len(duplicates)}")
            for prompt, count in list(duplicates.items())[:3]:
                question = prompt.split("Question:")[-1].split("\nAnswer:")[0].strip()[:80]
                print(f"    '{question}...' appears {count} times")

        unsteered_text = generate_steered_output(
            None,  # No steering
            model,
            tokenizer,
            generation_prompts,
            batch_size_per_prompt,
            num_prompts_per_rollout,
            max_new_tokens=5,  # Short answers for noun_qa mode (e.g., "an eye")
        )
        print(f"  Actual outputs generated: {len(unsteered_text)}")
        print(f"  Ratio: {len(unsteered_text) / (len(generation_prompts) * batch_size_per_prompt):.2f}x")
        # Extract answers
        def extract_answer(text):
            last_answer_idx = text.rfind("Answer:")
            if last_answer_idx != -1:
                answer = text[last_answer_idx + len("Answer:"):].strip()
                answer = answer.split('\n')[0].strip()
                return answer
            return text

        unsteered_answers = [extract_answer(text) for text in unsteered_text] if mode == "noun_qa_steering" else [get_cleaned_up_text(text) for text in unsteered_text]

        for layer in tqdm(layers, desc=f"Processing layers ({position_type})"):
            print(f"Processing layer {layer} at position {position_type}...")

            steering_vectors = []

            for pair in tqdm(bidirectional_pairs, desc="Generating steering vectors"):
                negative_prompts = negative_prompts_of_pair[pair]
                positive_prompts = positive_prompts_of_pair[pair]

                # Get steering vector using the same token positions
                steering_vector = get_steering_vector_fast(
                    model, tokenizer, negative_prompts, positive_prompts, layer=layer,
                    token_positions=token_positions_for_steering_vector
                )
                steering_vectors.append(steering_vector)
                steering_vectors_all_pairs_and_layers[pair][(position_type, layer)] = steering_vector

            # Generate steered text
            print(f"  Generating steered outputs...")
            print(f"    Number of steering vectors: {len(steering_vectors)}")
            print(f"    Number of prompts: {len(generation_prompts)}")
            print(f"    num_prompts_per_steering_vector: {ACTUAL_NUM_PROMPTS_PER_PAIR}")
            print(f"    batch_size_per_prompt: {batch_size_per_prompt}")
            print(f"    num_prompts_per_rollout: {num_prompts_per_rollout}")
            print(f"    Expected total outputs: {len(generation_prompts) * batch_size_per_prompt}")

            steered_text = generate_steered_output(
                steering_vectors,
                model,
                tokenizer,
                generation_prompts,
                batch_size_per_prompt,
                num_prompts_per_rollout,
                layer=layer,
                steering_multiplier=multiplier,
                token_to_steer=token_to_steer,
                num_prompts_per_steering_vector=ACTUAL_NUM_PROMPTS_PER_PAIR,
                max_new_tokens=5,  # Short answers for noun_qa mode (e.g., "an eye")
            )
            print(f"    Actual outputs generated: {len(steered_text)}")
            # For noun_qa_steering, extract just the generated answer
            if mode == "noun_qa_steering":
                def extract_answer(text):
                    # Find the last "Answer:" and extract everything after it
                    last_answer_idx = text.rfind("Answer:")
                    if last_answer_idx != -1:
                        answer = text[last_answer_idx + len("Answer:"):].strip()
                        # Take only first line of answer (before newline)
                        answer = answer.split('\n')[0].strip()
                        return answer
                    return text
                steered_text = [extract_answer(text) for text in steered_text]
            else:
                steered_text = [get_cleaned_up_text(text) for text in steered_text]
            steered_texts[f"{position_type}_{layer}"] = steered_text

            # Debug: Print detailed comparison for first layer and first position type
            if layer == layers[0] and position_type == "newline":
                print(f"\n{'='*80}")
                print(f"DETAILED COMPARISON: Layer {layer}, Position {position_type}")
                print(f"{'='*80}")
                print(f"Note: batch_size_per_prompt={batch_size_per_prompt}")
                print(f"Each unique prompt has {batch_size_per_prompt} generated outputs")

                # Show examples from first 2 bidirectional pairs
                for pair_idx in range(min(2, len(bidirectional_pairs))):
                    noun1, noun2 = bidirectional_pairs[pair_idx]
                    print(f"\n--- PAIR {pair_idx}: ({noun1} → {noun2}) ---")

                    # Show first 2 examples from this pair
                    start_idx = pair_idx * ACTUAL_NUM_PROMPTS_PER_PAIR
                    for example_idx in range(min(2, ACTUAL_NUM_PROMPTS_PER_PAIR)):
                        prompt_idx = start_idx + example_idx
                        # Each prompt has batch_size_per_prompt outputs
                        # Take the first output for this prompt
                        output_idx = prompt_idx * batch_size_per_prompt

                        # Extract question from prompt
                        prompt = generation_prompts[prompt_idx]
                        question = prompt.split("Question:")[-1].split("\nAnswer:")[0].strip()

                        print(f"\n  Example {example_idx + 1} (prompt_idx={prompt_idx}, output_idx={output_idx}):")
                        print(f"  Question: {question}")
                        print(f"  Expected answer (noun1): {noun1}")
                        print(f"  Full prompt (last 150 chars): ...{repr(prompt[-150:])}")
                        print(f"  Unsteered: {unsteered_answers[output_idx]}")
                        print(f"  Steered:   {steered_text[output_idx]}")
                        print(f"  Target noun (noun2): {noun2}")

                        # Check if steering worked
                        unsteered_has_noun1 = noun1.lower() in unsteered_answers[output_idx].lower()
                        unsteered_has_noun2 = noun2.lower() in unsteered_answers[output_idx].lower()
                        steered_has_noun1 = noun1.lower() in steered_text[output_idx].lower()
                        steered_has_noun2 = noun2.lower() in steered_text[output_idx].lower()

                        print(f"  Analysis: Unsteered has {noun1}={unsteered_has_noun1}, {noun2}={unsteered_has_noun2}")
                        print(f"            Steered has {noun1}={steered_has_noun1}, {noun2}={steered_has_noun2}")
                print(f"\n{'='*80}\n")

            # Calculate score: check if answer contains target noun
            scores[f"{position_type}_{layer}"] = 0
            unsteered_score = 0

            for i, (noun1, noun2) in enumerate(bidirectional_pairs):
                # Get steered texts for this pair
                # Need to account for batch_size_per_prompt: each prompt has multiple outputs
                start_output_idx = i * ACTUAL_NUM_PROMPTS_PER_PAIR * batch_size_per_prompt
                end_output_idx = (i + 1) * ACTUAL_NUM_PROMPTS_PER_PAIR * batch_size_per_prompt

                pair_steered = steered_text[start_output_idx:end_output_idx]
                pair_unsteered = unsteered_answers[start_output_idx:end_output_idx]

                # Count how many answers contain noun2 (target)
                steered_correct = sum(1 for text in pair_steered if noun2.lower() in text.lower())
                unsteered_correct = sum(1 for text in pair_unsteered if noun2.lower() in text.lower())

                scores[f"{position_type}_{layer}"] += (steered_correct / len(pair_steered)) / len(bidirectional_pairs)
                unsteered_score += (unsteered_correct / len(pair_unsteered)) / len(bidirectional_pairs)

            # Clean up GPU memory after each layer
            cleanup_gpu_memory()
            score = scores[f"{position_type}_{layer}"]

            print(f"Completed layer {layer}, position {position_type}")
            print(f"  Steered score:   {score:.3f}")
            print(f"  Unsteered score: {unsteered_score:.3f}")
            print(f"  Delta:           {score - unsteered_score:+.3f}")

    # Find best combination
    best_key = max(scores, key=scores.get)
    best_position, best_layer = best_key.rsplit("_", 1)
    best_layer = int(best_layer)

    print(f"\n{'='*60}")
    print(f"BEST CONFIGURATION")
    print(f"{'='*60}")
    print(f"Position: {best_position}")
    print(f"Layer: {best_layer}")
    print(f"Score: {scores[best_key]:.3f}")
    print(f"{'='*60}")

    # Prepare output data
    output_data = {
        "layers": layers,
        "steered_texts": steered_texts,
        "scores": scores,
        "generation_prompts": generation_prompts,
        "batch_size_per_prompt": batch_size_per_prompt,
        "batch_size_small": batch_size_small,
        "metadata": {
            "model_name": model_name,
            "timestamp": datetime.now().isoformat(),
            "num_layers": num_layers,
            "layer_fraction": LAYER_FRACTION,
            "steering_multiplier": multiplier,
            "steering_positions_tested": ["newline", "question_mark", "last_word"],
        },
        "best_position": best_position,
        "best_layer": best_layer,
        "best_score": scores[best_key],
    }

    # Save results
    save_data(output_data, output_file)
    print(f"Results saved to: {output_file}")

    # Save steering vectors for ALL bidirectional pairs
    os.makedirs(os.path.join(exp_dir, "steering_vectors"), exist_ok=True)
    for pair in bidirectional_pairs:
        save_dir = os.path.join(exp_dir, f"{pair[0]}_{pair[1]}", "steering_vectors")
        os.makedirs(save_dir, exist_ok=True)
        for position_type in ["newline", "question_mark", "last_word"]:
            for layer in layers:
                save_file = os.path.join(save_dir, f"steering_vector_{position_type}_{layer}.pkl")
                if os.path.exists(save_file):
                    print(
                        f"Steering vector for {pair} at position {position_type}, layer {layer} already exists: {save_file}"
                    )
                    continue
                steering_vector = steering_vectors_all_pairs_and_layers[pair][(position_type, layer)]
                torch.save(steering_vector, save_file)
                print(f"Saved steering vector for {pair} at position {position_type}, layer {layer} to {save_file}")


if __name__ == "__main__":
    parser = get_common_args()
    args = parser.parse_args()

    # Load model once
    print("Loading model...")
    model, tokenizer = get_model(args.model_name)

    if args.mode == "noun_qa_steering":
        pairs = NOUN_QA_PAIRS
    elif args.mode == "rhyme_family_steering":
        pairs = RHYME_FAMILY_PAIRS
    else:
        raise ValueError(f"Unsupported mode: {args.mode}")

    try:
        main(
            args.mode,
            args.model_name,
            model,
            tokenizer,
            pairs,
            args.output_dir,
            args.num_prompts,
            args.LAYER_FRACTION,
            args.multiplier,
        )
    finally:
        # Cleanup
        del model, tokenizer
        cleanup_gpu_memory()

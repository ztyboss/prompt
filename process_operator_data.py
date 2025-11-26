#!/usr/bin/env python3
"""Process data for operator selection meta-learning training.

This script prepares training data in the format required for the operator
selection framework, including:
- Standard prompt format with questions
- UID/index for GRPO grouping of K samples per question
- Ground truth answers for reward computation
- Data source identifiers
"""

import os
import json
import argparse
from pathlib import Path
from typing import List, Dict, Any, Union
import pandas as pd
from tqdm import tqdm


def load_json_data(file_path: str) -> List[Dict[str, Any]]:
    """Load data from JSON file.

    Args:
        file_path: Path to JSON file

    Returns:
        List of data items
    """
    with open(file_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    return data


def process_gsm8k_data(data: List[Dict], data_source: str = "gsm8k") -> List[Dict]:
    """Process GSM8K format data.

    Expected format:
    {
        "question": "...",
        "answer": "..."
    }
    """
    processed = []
    for idx, item in enumerate(tqdm(data, desc="Processing GSM8K")):
        # Extract question and answer
        question = item.get("question", "")
        answer = item.get("answer", "")

        # Extract numerical answer if present
        if "####" in answer:
            ground_truth = answer.split("####")[-1].strip()
        else:
            ground_truth = answer

        processed.append({
            "prompt": [{"role": "user", "content": question}],
            "extra_info": {
                "index": idx,  # CRITICAL for GRPO grouping
                "ground_truth": ground_truth,
                "original_answer": answer
            },
            "data_source": data_source,
            "reward_model": {
                "style": "rule",
                "ground_truth": [ground_truth]
            },
            "ability": "math_reasoning"
        })

    return processed


def process_qa_data(data: List[Dict], data_source: str = "qa") -> List[Dict]:
    """Process question-answering format data.

    Expected format:
    {
        "question": "...",
        "answer": "..." or ["...", "..."]
    }
    """
    processed = []
    for idx, item in enumerate(tqdm(data, desc=f"Processing {data_source}")):
        question = item.get("question", "")
        answer = item.get("answer", "")

        # Normalize answer to list format
        if isinstance(answer, str):
            answers = [answer]
        elif isinstance(answer, list):
            answers = answer
        else:
            answers = [str(answer)]

        processed.append({
            "prompt": [{"role": "user", "content": question}],
            "extra_info": {
                "index": idx,  # CRITICAL for GRPO grouping
                "ground_truth": answers[0] if len(answers) == 1 else answers,
            },
            "data_source": data_source,
            "reward_model": {
                "style": "rule",
                "ground_truth": answers
            },
            "ability": "qa"
        })

    return processed


def process_code_data(data: List[Dict], data_source: str = "code") -> List[Dict]:
    """Process code generation format data.

    Expected format:
    {
        "prompt": "...",
        "canonical_solution": "...",
        "test": "..."
    }
    """
    processed = []
    for idx, item in enumerate(tqdm(data, desc=f"Processing {data_source}")):
        prompt = item.get("prompt", "")
        solution = item.get("canonical_solution", "")

        processed.append({
            "prompt": [{"role": "user", "content": prompt}],
            "extra_info": {
                "index": idx,  # CRITICAL for GRPO grouping
                "ground_truth": solution,
                "test_cases": item.get("test", "")
            },
            "data_source": data_source,
            "reward_model": {
                "style": "rule",
                "ground_truth": [solution]
            },
            "ability": "code_generation"
        })

    return processed


def process_generic_data(
    data: List[Dict],
    data_source: str,
    question_key: str = "question",
    answer_key: str = "answer"
) -> List[Dict]:
    """Process generic format data.

    Args:
        data: List of data items
        data_source: Dataset identifier
        question_key: Key for question field
        answer_key: Key for answer field

    Returns:
        List of processed items
    """
    processed = []
    for idx, item in enumerate(tqdm(data, desc=f"Processing {data_source}")):
        question = item.get(question_key, "")
        answer = item.get(answer_key, "")

        # Normalize answer
        if isinstance(answer, str):
            answers = [answer]
        elif isinstance(answer, list):
            answers = answer
        else:
            answers = [str(answer)]

        processed.append({
            "prompt": [{"role": "user", "content": question}],
            "extra_info": {
                "index": idx,  # CRITICAL for GRPO grouping
                "ground_truth": answers[0] if len(answers) == 1 else answers,
            },
            "data_source": data_source,
            "reward_model": {
                "style": "rule",
                "ground_truth": answers
            },
            "ability": "general"
        })

    return processed


def save_to_parquet(data: List[Dict], output_path: str):
    """Save processed data to parquet file.

    Args:
        data: List of processed items
        output_path: Path to output parquet file
    """
    df = pd.DataFrame(data)
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    df.to_parquet(output_path, index=False)
    print(f"Saved {len(data)} items to {output_path}")


def main():
    parser = argparse.ArgumentParser(
        description="Process data for operator selection training"
    )
    parser.add_argument(
        "--input",
        type=str,
        required=True,
        help="Path to input JSON file"
    )
    parser.add_argument(
        "--output",
        type=str,
        required=True,
        help="Path to output parquet file"
    )
    parser.add_argument(
        "--data-source",
        type=str,
        default="custom",
        help="Data source identifier"
    )
    parser.add_argument(
        "--format",
        type=str,
        choices=["gsm8k", "qa", "code", "generic"],
        default="generic",
        help="Input data format"
    )
    parser.add_argument(
        "--question-key",
        type=str,
        default="question",
        help="Key for question field (for generic format)"
    )
    parser.add_argument(
        "--answer-key",
        type=str,
        default="answer",
        help="Key for answer field (for generic format)"
    )

    args = parser.parse_args()

    # Load data
    print(f"Loading data from {args.input}...")
    data = load_json_data(args.input)
    print(f"Loaded {len(data)} items")

    # Process based on format
    if args.format == "gsm8k":
        processed = process_gsm8k_data(data, args.data_source)
    elif args.format == "qa":
        processed = process_qa_data(data, args.data_source)
    elif args.format == "code":
        processed = process_code_data(data, args.data_source)
    else:  # generic
        processed = process_generic_data(
            data,
            args.data_source,
            args.question_key,
            args.answer_key
        )

    # Save to parquet
    save_to_parquet(processed, args.output)

    # Print sample
    print("\nSample processed item:")
    print(json.dumps(processed[0], indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

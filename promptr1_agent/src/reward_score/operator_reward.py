"""Reward function for operator selection meta-learning.

This module computes rewards based on answer correctness and
operator selection validity for the meta-learning framework.
"""

import re
import json
import string
from typing import Dict, List, Any, Union, Optional
from collections import Counter


def normalize_answer(s: str) -> str:
    """Normalize answer for comparison.

    Args:
        s: Answer string

    Returns:
        Normalized string
    """
    def remove_articles(text):
        return re.sub(r'\b(a|an|the)\b', ' ', text)

    def white_space_fix(text):
        return ' '.join(text.split())

    def remove_punc(text):
        exclude = set(string.punctuation)
        return ''.join(ch for ch in text if ch not in exclude)

    def lower(text):
        return text.lower()

    return white_space_fix(remove_articles(remove_punc(lower(s))))


def exact_match(prediction: str, ground_truth: Union[str, List[str]]) -> bool:
    """Check exact match after normalization.

    Args:
        prediction: Predicted answer
        ground_truth: Ground truth answer(s)

    Returns:
        True if exact match found
    """
    if isinstance(ground_truth, str):
        ground_truth = [ground_truth]

    normalized_pred = normalize_answer(prediction)
    return any(normalized_pred == normalize_answer(gt) for gt in ground_truth)


def f1_score(prediction: str, ground_truth: Union[str, List[str]]) -> float:
    """Compute F1 score at token level.

    Args:
        prediction: Predicted answer
        ground_truth: Ground truth answer(s)

    Returns:
        Maximum F1 score across all ground truths
    """
    if isinstance(ground_truth, str):
        ground_truth = [ground_truth]

    def _f1_score(prediction, ground_truth):
        pred_tokens = normalize_answer(prediction).split()
        truth_tokens = normalize_answer(ground_truth).split()

        if len(pred_tokens) == 0 or len(truth_tokens) == 0:
            return int(pred_tokens == truth_tokens)

        common = Counter(pred_tokens) & Counter(truth_tokens)
        num_same = sum(common.values())

        if num_same == 0:
            return 0

        precision = 1.0 * num_same / len(pred_tokens)
        recall = 1.0 * num_same / len(truth_tokens)
        f1 = (2 * precision * recall) / (precision + recall)
        return f1

    return max(_f1_score(prediction, gt) for gt in ground_truth)


def substring_match(prediction: str, ground_truth: Union[str, List[str]]) -> bool:
    """Check if ground truth is substring of prediction.

    Args:
        prediction: Predicted answer
        ground_truth: Ground truth answer(s)

    Returns:
        True if any ground truth is substring of prediction
    """
    if isinstance(ground_truth, str):
        ground_truth = [ground_truth]

    normalized_pred = normalize_answer(prediction)
    return any(normalize_answer(gt) in normalized_pred for gt in ground_truth)


def extract_answer_from_response(response: str) -> Optional[str]:
    """Extract answer from model response.

    Looks for patterns like:
    - Final Answer: ...
    - Answer: ...
    - So the final answer is: ...
    - X equals Y
    - X is Y

    Args:
        response: Full model response

    Returns:
        Extracted answer string or None
    """
    # Pattern 1: Final Answer:
    pattern1 = r'[Ff]inal [Aa]nswer:?\s*(.+?)(?:<|\n\n|$)'
    matches = re.findall(pattern1, response, re.DOTALL)
    if matches:
        return matches[-1].strip()

    # Pattern 2: Answer:
    pattern2 = r'Answer:?\s*(.+?)(?:<|\n\n|$)'
    matches = re.findall(pattern2, response, re.DOTALL)
    if matches:
        return matches[-1].strip()

    # Pattern 3: So the final answer is:
    pattern3 = r'[Ss]o the final answer is:?\s*(.+?)(?:<|\n\n|$)'
    matches = re.findall(pattern3, response, re.DOTALL)
    if matches:
        return matches[-1].strip()

    # Pattern 4: The answer is:
    pattern4 = r'[Tt]he answer is:?\s*(.+?)(?:<|\n\n|$)'
    matches = re.findall(pattern4, response, re.DOTALL)
    if matches:
        return matches[-1].strip()

    # If no pattern found, return None
    return None


def extract_short_answer(full_answer: str, ground_truth: Union[str, List[str]]) -> str:
    """Extract short answer from a longer response for better matching.

    This helps with cases like:
    - "15 + 27 equals 42" -> "42" (when ground_truth is "42")
    - "The capital of Japan is Tokyo" -> "Tokyo" (when ground_truth is "Tokyo")

    Args:
        full_answer: The full answer string from model
        ground_truth: Ground truth answer(s) for reference

    Returns:
        Extracted short answer or original if no extraction possible
    """
    if isinstance(ground_truth, str):
        ground_truths = [ground_truth]
    else:
        ground_truths = ground_truth

    # First check if ground truth is directly in the answer
    for gt in ground_truths:
        gt_normalized = normalize_answer(gt)
        if gt_normalized in normalize_answer(full_answer):
            return gt  # Return the ground truth itself as extracted answer

    # Try to extract answer after common patterns
    patterns = [
        r'(?:equals?|is|=)\s*([\d,.]+)',  # "equals 42", "is 72", "= 42"
        r'(?:equals?|is)\s+([A-Z][a-zA-Z]+)',  # "is Tokyo"
        r'(?:answer|result)(?:\s+is)?:?\s*([\w,.]+)',  # "answer: 42"
    ]

    for pattern in patterns:
        matches = re.findall(pattern, full_answer, re.IGNORECASE)
        if matches:
            return matches[-1].strip()

    return full_answer


def extract_operator_info(response: str) -> Dict[str, Any]:
    """Extract operator selection information from response.

    Args:
        response: Full model response

    Returns:
        Dict with operator info: selected_operators, code_valid, final_answer, etc.
    """
    # Extract operator_result from response
    pattern = r'<operator_result>(.*?)</operator_result>'
    matches = re.findall(pattern, response, re.DOTALL)

    if not matches:
        return {
            "selected_operators": [],
            "code_valid": False,
            "formatted_prompt": "",
            "final_answer": "",
            "error": "No operator result found"
        }

    try:
        result = json.loads(matches[0])
        return {
            "selected_operators": result.get("selected_operators", []),
            "code_valid": result.get("code_valid", True),
            "formatted_prompt": result.get("formatted_prompt", ""),
            "generated_code": result.get("generated_code", ""),
            "final_answer": result.get("final_answer", ""),  # Get the actual answer from large model
        }
    except json.JSONDecodeError:
        return {
            "selected_operators": [],
            "code_valid": False,
            "formatted_prompt": "",
            "final_answer": "",
            "error": "Invalid JSON in operator result"
        }


def compute_operator_reward(
    data_source: str,
    solution_str: str,
    ground_truth: Union[str, List[str]],
    extra_info: Optional[Dict[str, Any]] = None
) -> Dict[str, Any]:
    """Compute reward for operator selection.

    Args:
        data_source: Dataset identifier
        solution_str: Full solution string from model
        ground_truth: Ground truth answer(s)
        extra_info: Optional extra information

    Returns:
        Dict with:
        - score: Main reward (0/1)
        - acc: Accuracy (0/1)
        - selected_operators: List of operators used
        - code_valid: Whether generated code was valid
        - f1: F1 score
        - has_answer: Whether answer was extracted
    """
    # Extract operator information
    operator_info = extract_operator_info(solution_str)

    # Check if code execution failed
    if not operator_info["code_valid"]:
        return {
            "score": -0.5,  # Penalty for invalid code
            "acc": 0.0,
            "selected_operators": operator_info["selected_operators"],
            "code_valid": False,
            "f1": 0.0,
            "has_answer": False
        }

    # First try to get final_answer from operator result (from large model execution)
    predicted_answer = operator_info.get("final_answer", "")

    # If final_answer is empty, try to extract from model response patterns
    if not predicted_answer:
        predicted_answer = extract_answer_from_response(solution_str)

    if not predicted_answer:
        # No answer found - partial penalty
        return {
            "score": -0.3,
            "acc": 0.0,
            "selected_operators": operator_info["selected_operators"],
            "code_valid": operator_info["code_valid"],
            "f1": 0.0,
            "has_answer": False
        }

    # Try to extract short answer for better matching
    short_answer = extract_short_answer(predicted_answer, ground_truth)

    # Compute correctness using short answer first, fallback to full answer
    em = exact_match(short_answer, ground_truth)
    if not em:
        em = exact_match(predicted_answer, ground_truth)

    f1 = max(f1_score(short_answer, ground_truth), f1_score(predicted_answer, ground_truth))
    substr = substring_match(predicted_answer, ground_truth)

    # Determine main reward
    if em:
        reward = 1.0
    elif f1 > 0.5:
        reward = f1  # Partial credit for high F1
    elif substr:
        reward = 0.3  # Small credit for substring match
    else:
        reward = 0.0

    return {
        "score": reward,
        "acc": 1.0 if em else 0.0,
        "selected_operators": operator_info["selected_operators"],
        "code_valid": operator_info["code_valid"],
        "f1": f1,
        "has_answer": True,
        "exact_match": em,
        "substring_match": substr
    }

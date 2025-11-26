#!/usr/bin/env python3
"""Full evaluation on real datasets.

This script runs operator selection meta-learning evaluation on
multiple real-world datasets (gsm8k, hotpot, triviaqa, etc.)

Usage:
    source setup_proxy.sh
    python run_full_eval.py [--samples N] [--k K] [--datasets NAMES]
"""

import sys
import os
import json
import argparse
import numpy as np
import pandas as pd
from collections import defaultdict
from datetime import datetime

sys.path.insert(0, '/HSS/zty/ZTY/r2_prompt/Prompt-R1')


def extract_question_from_prompt(prompt_content: str) -> str:
    """Extract the core question from the formatted prompt."""
    # The prompt starts with "Question: ..."
    if prompt_content.startswith("Question:"):
        # Find where the question ends (before "First, provide...")
        end_idx = prompt_content.find("\nFirst,")
        if end_idx > 0:
            return prompt_content[10:end_idx].strip()  # Skip "Question: "
    return prompt_content[:200]  # Fallback


def get_ground_truth(row) -> str:
    """Extract ground truth from row."""
    reward_model = row.get('reward_model', {})
    if isinstance(reward_model, dict):
        gt = reward_model.get('ground_truth', '')
        if isinstance(gt, np.ndarray):
            gt = gt[0] if len(gt) > 0 else ''
        elif isinstance(gt, list):
            gt = gt[0] if len(gt) > 0 else ''
        return str(gt)
    return ''


def run_evaluation(datasets: list, samples_per_dataset: int, k_samples: int):
    """Run evaluation on specified datasets."""

    # Check proxy
    proxy = os.environ.get('HTTP_PROXY', '')
    api_key = os.environ.get('OPENAI_API_KEY', '')
    if not proxy or not api_key:
        print("ERROR: Please run 'source setup_proxy.sh' first")
        return None

    print("="*70)
    print("Operator Selection Meta-Learning - Full Evaluation")
    print("="*70)
    print(f"Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"Proxy: {proxy}")
    print(f"API Key: {api_key[:20]}...")
    print()

    # Import components
    from promptr1_agent.tool.tools.operator_selector import OperatorSelectorTool
    from promptr1_agent.src.reward_score.operator_reward import compute_operator_reward

    # Initialize tool
    tool = OperatorSelectorTool()
    print(f"Selector Model: {tool.selector_model}")
    print(f"Executor Model: {tool.executor_model}")
    print(f"Samples per dataset: {samples_per_dataset}")
    print(f"K samples per question: {k_samples}")
    print()

    eval_dir = '/HSS/zty/ZTY/r2_prompt/Prompt-R1/dataset/eval_data/'

    # Results storage
    all_results = []
    dataset_stats = {}
    operator_stats = defaultdict(lambda: {'count': 0, 'reward_sum': 0.0, 'correct': 0})
    ability_stats = defaultdict(lambda: {'count': 0, 'reward_sum': 0.0, 'correct': 0})

    for dataset_name in datasets:
        dataset_file = os.path.join(eval_dir, f"{dataset_name}.parquet")
        if not os.path.exists(dataset_file):
            print(f"\n⚠ Dataset {dataset_name} not found, skipping...")
            continue

        df = pd.read_parquet(dataset_file)
        print(f"\n{'='*70}")
        print(f"Dataset: {dataset_name} ({len(df)} total, sampling {min(samples_per_dataset, len(df))}")
        print(f"{'='*70}")

        # Sample from dataset
        sample_indices = np.random.choice(len(df), min(samples_per_dataset, len(df)), replace=False)

        dataset_results = []

        for idx, q_idx in enumerate(sample_indices):
            row = df.iloc[q_idx]

            # Extract question and ground truth
            prompt = row['prompt']
            if isinstance(prompt, np.ndarray):
                prompt = prompt.tolist()
            prompt_content = prompt[0]['content']
            question = extract_question_from_prompt(prompt_content)
            ground_truth = get_ground_truth(row)
            ability = row.get('ability', 'unknown')

            if not ground_truth:
                print(f"  [{idx+1}] Skipping - no ground truth")
                continue

            print(f"\n  [{idx+1}/{len(sample_indices)}] Q: {question[:60]}...")
            print(f"      GT: {ground_truth}")

            question_samples = []

            # Sample K strategies
            for k in range(k_samples):
                try:
                    result = tool.execute({"question": question, "execute_answer": True})
                    data = json.loads(result["content"])

                    operators = data.get('selected_operators', ['zero_shot'])
                    final_answer = data.get('final_answer', '')
                    code_valid = data.get('code_valid', True)

                    # Compute reward
                    solution_str = f"<operator_result>{json.dumps(data)}</operator_result>"
                    reward_result = compute_operator_reward(
                        data_source=dataset_name,
                        solution_str=solution_str,
                        ground_truth=ground_truth
                    )

                    reward = reward_result['score']
                    em = reward_result.get('exact_match', False)

                    # Track stats
                    for op in operators:
                        operator_stats[op]['count'] += 1
                        operator_stats[op]['reward_sum'] += reward
                        if em:
                            operator_stats[op]['correct'] += 1

                    ability_stats[ability]['count'] += 1
                    ability_stats[ability]['reward_sum'] += reward
                    if em:
                        ability_stats[ability]['correct'] += 1

                    question_samples.append({
                        'dataset': dataset_name,
                        'question': question[:100],
                        'ground_truth': ground_truth,
                        'ability': ability,
                        'sample_idx': k,
                        'operators': operators,
                        'answer': final_answer[:100] if final_answer else '',
                        'reward': reward,
                        'exact_match': em,
                        'code_valid': code_valid
                    })

                    print(f"      K{k+1}: {operators} -> R={reward:.2f} EM={em}")

                except Exception as e:
                    print(f"      K{k+1}: Error - {str(e)[:50]}")
                    question_samples.append({
                        'dataset': dataset_name,
                        'sample_idx': k,
                        'operators': [],
                        'reward': -0.5,
                        'exact_match': False,
                        'error': str(e)
                    })

            # Compute GRPO advantages
            if len(question_samples) >= 2:
                rewards = [s['reward'] for s in question_samples]
                mean_r = np.mean(rewards)
                std_r = np.std(rewards) + 1e-6
                for s in question_samples:
                    s['advantage'] = (s['reward'] - mean_r) / std_r

            dataset_results.extend(question_samples)

        # Dataset summary
        if dataset_results:
            avg_reward = np.mean([r['reward'] for r in dataset_results])
            em_rate = np.mean([r['exact_match'] for r in dataset_results]) * 100
            dataset_stats[dataset_name] = {
                'samples': len(dataset_results),
                'avg_reward': avg_reward,
                'em_rate': em_rate
            }
            print(f"\n  📊 {dataset_name}: Avg Reward={avg_reward:.3f}, EM={em_rate:.1f}%")

        all_results.extend(dataset_results)

    # Final Summary
    print("\n" + "="*70)
    print("FINAL SUMMARY")
    print("="*70)

    if all_results:
        total = len(all_results)
        avg_reward = np.mean([r['reward'] for r in all_results])
        em_rate = np.mean([r['exact_match'] for r in all_results]) * 100
        positive = sum(1 for r in all_results if r['reward'] > 0)

        print(f"\nOverall Statistics:")
        print(f"  Total Samples: {total}")
        print(f"  Average Reward: {avg_reward:.3f}")
        print(f"  Exact Match Rate: {em_rate:.1f}%")
        print(f"  Positive Rewards: {positive} ({100*positive/total:.1f}%)")

        print(f"\nPer-Dataset Results:")
        for ds, stats in sorted(dataset_stats.items(), key=lambda x: -x[1]['em_rate']):
            print(f"  {ds:20s}: EM={stats['em_rate']:5.1f}%, Reward={stats['avg_reward']:.3f} (n={stats['samples']})")

        print(f"\nPer-Operator Statistics:")
        for op, stats in sorted(operator_stats.items(), key=lambda x: -x[1]['count']):
            avg = stats['reward_sum'] / stats['count'] if stats['count'] > 0 else 0
            em = 100 * stats['correct'] / stats['count'] if stats['count'] > 0 else 0
            print(f"  {op:20s}: {stats['count']:4d} uses, EM={em:5.1f}%, Avg Reward={avg:.3f}")

        print(f"\nPer-Ability Statistics:")
        for ab, stats in sorted(ability_stats.items(), key=lambda x: -x[1]['count']):
            avg = stats['reward_sum'] / stats['count'] if stats['count'] > 0 else 0
            em = 100 * stats['correct'] / stats['count'] if stats['count'] > 0 else 0
            print(f"  {ab:20s}: {stats['count']:4d} samples, EM={em:5.1f}%, Avg Reward={avg:.3f}")

    print("\n" + "="*70)
    print("GRPO Training Insights:")
    print("  - Operators with higher EM rates should be preferred")
    print("  - Different abilities may benefit from different operators")
    print("  - Advantage normalization ensures fair comparison within each question")
    print("="*70)

    return all_results, dataset_stats, operator_stats


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Run full evaluation')
    parser.add_argument('--samples', type=int, default=10, help='Samples per dataset')
    parser.add_argument('--k', type=int, default=4, help='K samples per question')
    parser.add_argument('--datasets', type=str, default='gsm8k,hotpot,triviaqa_ood,MathQA_ood',
                        help='Comma-separated dataset names')
    args = parser.parse_args()

    datasets = args.datasets.split(',')
    results = run_evaluation(datasets, args.samples, args.k)

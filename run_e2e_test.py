#!/usr/bin/env python3
"""End-to-end test of the Operator Selection Meta-Learning Framework.

This script simulates the full training loop without requiring distributed training:
1. Load data from parquet
2. For each question, sample K operator strategies
3. Execute each strategy and get rewards
4. Compute GRPO advantages
5. Display results

Usage:
    source setup_proxy.sh
    python run_e2e_test.py
"""

import sys
import os
import json
import numpy as np
from collections import defaultdict

sys.path.insert(0, '/HSS/zty/ZTY/r2_prompt/Prompt-R1')

def main():
    print("="*70)
    print("Operator Selection Meta-Learning - End-to-End Test")
    print("="*70)
    print()

    # Check proxy
    proxy = os.environ.get('HTTP_PROXY', '')
    api_key = os.environ.get('OPENAI_API_KEY', '')
    if not proxy or not api_key:
        print("ERROR: Please run 'source setup_proxy.sh' first")
        return

    print(f"Proxy: {proxy}")
    print(f"API Key: {api_key[:20]}...")
    print()

    # Import components
    import pandas as pd
    from promptr1_agent.tool.tools.operator_selector import OperatorSelectorTool
    from promptr1_agent.src.reward_score.operator_reward import compute_operator_reward

    # Load training data
    print("Loading training data...")
    df = pd.read_parquet('/HSS/zty/ZTY/r2_prompt/Prompt-R1/data/operator_training/train.parquet')
    print(f"Loaded {len(df)} samples")
    print()

    # Initialize tool
    tool = OperatorSelectorTool()
    print(f"Selector Model: {tool.selector_model}")
    print(f"Executor Model: {tool.executor_model}")
    print()

    # GRPO Configuration
    K = 4  # Number of samples per question (GRPO standard)
    num_questions = 10  # All questions in the dataset

    print(f"GRPO Config: K={K} samples per question, {num_questions} questions")
    print()

    # Simulate GRPO training loop
    all_results = []
    operator_stats = defaultdict(lambda: {'count': 0, 'reward_sum': 0.0})

    for q_idx in range(min(num_questions, len(df))):
        row = df.iloc[q_idx]

        # Extract question and ground truth
        prompt = row['prompt']
        if isinstance(prompt, np.ndarray):
            prompt = prompt.tolist()
        question = prompt[0]['content']
        ground_truth = row['extra_info'].get('ground_truth', '')
        uid = row['extra_info'].get('index', q_idx)

        print(f"\n{'='*70}")
        print(f"Question {q_idx+1} (UID={uid}): {question[:60]}..." if len(question) > 60 else f"Question {q_idx+1} (UID={uid}): {question}")
        print(f"Ground Truth: {ground_truth}")
        print(f"{'='*70}")

        question_samples = []

        # Sample K strategies
        for k in range(K):
            print(f"\n  --- Sample {k+1}/{K} ---")

            try:
                # Execute operator selection
                result = tool.execute({"question": question, "execute_answer": True})
                data = json.loads(result["content"])

                operators = data.get('selected_operators', ['zero_shot'])
                final_answer = data.get('final_answer', '')
                code_valid = data.get('code_valid', False)

                print(f"  Operators: {operators}")
                print(f"  Answer: {final_answer[:80]}..." if len(final_answer) > 80 else f"  Answer: {final_answer}")

                # Compute reward
                # Build solution string with operator_result tag (simulating model output)
                solution_str = f"<operator_result>{json.dumps(data)}</operator_result>"

                reward_result = compute_operator_reward(
                    data_source="test",
                    solution_str=solution_str,
                    ground_truth=ground_truth
                )

                reward = reward_result['score']
                print(f"  Reward: {reward:.2f} (EM: {reward_result.get('exact_match', False)}, F1: {reward_result.get('f1', 0):.2f})")

                # Track stats
                for op in operators:
                    operator_stats[op]['count'] += 1
                    operator_stats[op]['reward_sum'] += reward

                question_samples.append({
                    'uid': uid,
                    'sample_idx': k,
                    'operators': operators,
                    'reward': reward,
                    'answer': final_answer[:100]
                })

            except Exception as e:
                print(f"  Error: {str(e)}")
                question_samples.append({
                    'uid': uid,
                    'sample_idx': k,
                    'operators': [],
                    'reward': -0.5,
                    'error': str(e)
                })

        # Compute GRPO advantages for this question
        rewards = [s['reward'] for s in question_samples]
        mean_reward = np.mean(rewards)
        std_reward = np.std(rewards) + 1e-6

        print(f"\n  GRPO Advantage Computation:")
        print(f"  Rewards: {rewards}")
        print(f"  Mean: {mean_reward:.3f}, Std: {std_reward:.3f}")

        for i, s in enumerate(question_samples):
            advantage = (s['reward'] - mean_reward) / std_reward
            s['advantage'] = advantage
            print(f"  Sample {i+1}: reward={s['reward']:.2f} -> advantage={advantage:+.3f}")

        all_results.extend(question_samples)

    # Summary
    print("\n" + "="*70)
    print("SUMMARY")
    print("="*70)

    total_samples = len(all_results)
    positive_rewards = sum(1 for r in all_results if r['reward'] > 0)
    avg_reward = np.mean([r['reward'] for r in all_results])

    print(f"\nTotal Samples: {total_samples}")
    print(f"Positive Rewards: {positive_rewards} ({100*positive_rewards/total_samples:.1f}%)")
    print(f"Average Reward: {avg_reward:.3f}")

    print(f"\nOperator Usage Statistics:")
    for op, stats in sorted(operator_stats.items(), key=lambda x: -x[1]['count']):
        avg = stats['reward_sum'] / stats['count'] if stats['count'] > 0 else 0
        print(f"  {op}: {stats['count']} times, avg_reward={avg:.3f}")

    print("\n" + "="*70)
    print("GRPO Training would now:")
    print("  1. Increase probability of samples with positive advantages")
    print("  2. Decrease probability of samples with negative advantages")
    print("  3. Over time, learn which operators work best for each question type")
    print("="*70)

    return all_results


if __name__ == "__main__":
    results = main()

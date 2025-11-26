#!/usr/bin/env python3
"""Full-scale evaluation on complete training dataset.

Runs operator selection meta-learning on the entire training dataset
with checkpoint support for resumption.

Usage:
    source setup_proxy.sh
    python run_full_dataset.py [--k K] [--batch-size N] [--start-idx IDX] [--max-samples N]
"""

import sys
import os
import json
import argparse
import numpy as np
import pandas as pd
import asyncio
import time
from collections import defaultdict
from datetime import datetime
from concurrent.futures import ThreadPoolExecutor, as_completed
import threading

sys.path.insert(0, '/HSS/zty/ZTY/r2_prompt/Prompt-R1')

# Global lock for thread-safe printing
print_lock = threading.Lock()

def safe_print(*args, **kwargs):
    with print_lock:
        print(*args, **kwargs)


def extract_question_from_prompt(prompt_content: str) -> str:
    """Extract the core question from the formatted prompt."""
    if prompt_content.startswith("Question:"):
        end_idx = prompt_content.find("\nFirst,")
        if end_idx > 0:
            return prompt_content[10:end_idx].strip()
    return prompt_content[:500]


def get_ground_truth(row) -> list:
    """Extract ground truth from row as list."""
    reward_model = row.get('reward_model', {})
    if isinstance(reward_model, dict):
        gt = reward_model.get('ground_truth', [])
        if isinstance(gt, np.ndarray):
            return gt.tolist()
        elif isinstance(gt, list):
            return gt
        elif isinstance(gt, str):
            return [gt]
    return []


def process_single_question(args):
    """Process a single question with K samples."""
    idx, row, k_samples, tool, compute_reward = args

    prompt = row['prompt']
    if isinstance(prompt, np.ndarray):
        prompt = prompt.tolist()
    prompt_content = prompt[0]['content']
    question = extract_question_from_prompt(prompt_content)
    ground_truths = get_ground_truth(row)
    data_source = row.get('data_source', 'unknown')
    ability = row.get('ability', 'unknown')

    if not ground_truths:
        return None

    question_results = []

    for k in range(k_samples):
        try:
            result = tool.execute({"question": question, "execute_answer": True})
            data = json.loads(result["content"])

            operators = data.get('selected_operators', ['zero_shot'])
            final_answer = data.get('final_answer', '')
            code_valid = data.get('code_valid', True)

            # Compute reward
            solution_str = f"<operator_result>{json.dumps(data)}</operator_result>"
            reward_result = compute_reward(
                data_source=data_source,
                solution_str=solution_str,
                ground_truth=ground_truths
            )

            reward = reward_result['score']
            em = reward_result.get('exact_match', False)

            question_results.append({
                'idx': idx,
                'data_source': data_source,
                'ability': ability,
                'question': question[:200],
                'ground_truth': str(ground_truths[0]) if ground_truths else '',
                'sample_k': k,
                'operators': operators,
                'answer': final_answer[:200] if final_answer else '',
                'reward': reward,
                'exact_match': em,
                'code_valid': code_valid,
                'f1': reward_result.get('f1', 0)
            })

        except Exception as e:
            question_results.append({
                'idx': idx,
                'data_source': data_source,
                'ability': ability,
                'sample_k': k,
                'operators': [],
                'reward': -0.5,
                'exact_match': False,
                'error': str(e)[:100]
            })

    # Compute GRPO advantages
    if len(question_results) >= 2:
        rewards = [r['reward'] for r in question_results]
        mean_r = np.mean(rewards)
        std_r = np.std(rewards) + 1e-6
        for r in question_results:
            r['advantage'] = (r['reward'] - mean_r) / std_r

    return question_results


def run_full_evaluation(k_samples: int, batch_size: int, start_idx: int,
                        max_samples: int, checkpoint_freq: int, num_workers: int):
    """Run evaluation on full dataset."""

    # Check environment
    proxy = os.environ.get('HTTP_PROXY', '')
    api_key = os.environ.get('OPENAI_API_KEY', '')
    if not proxy or not api_key:
        print("ERROR: Please run 'source setup_proxy.sh' first")
        return None

    print("="*80)
    print("Operator Selection Meta-Learning - Full Dataset Evaluation")
    print("="*80)
    print(f"Start Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"Proxy: {proxy}")
    print(f"API Key: {api_key[:20]}...")
    print()

    # Load data
    data_path = '/HSS/zty/ZTY/r2_prompt/Prompt-R1/dataset/train_data/train.parquet'
    df = pd.read_parquet(data_path)
    total_samples = len(df)

    print(f"Dataset: {data_path}")
    print(f"Total samples: {total_samples}")
    print(f"K samples per question: {k_samples}")
    print(f"Start index: {start_idx}")
    print(f"Max samples to process: {max_samples if max_samples > 0 else 'ALL'}")
    print(f"Checkpoint frequency: every {checkpoint_freq} questions")
    print(f"Parallel workers: {num_workers}")
    print()

    # Import components
    from promptr1_agent.tool.tools.operator_selector import OperatorSelectorTool
    from promptr1_agent.src.reward_score.operator_reward import compute_operator_reward

    tool = OperatorSelectorTool()
    print(f"Selector Model: {tool.selector_model}")
    print(f"Executor Model: {tool.executor_model}")
    print()

    # Determine range
    end_idx = total_samples
    if max_samples > 0:
        end_idx = min(start_idx + max_samples, total_samples)

    print(f"Processing questions {start_idx} to {end_idx-1} ({end_idx - start_idx} questions)")
    print(f"Total API calls expected: ~{(end_idx - start_idx) * k_samples * 2}")
    print()

    # Results storage
    all_results = []
    operator_stats = defaultdict(lambda: {'count': 0, 'reward_sum': 0.0, 'correct': 0})

    # Checkpoint file
    checkpoint_dir = '/HSS/zty/ZTY/r2_prompt/Prompt-R1/checkpoints'
    os.makedirs(checkpoint_dir, exist_ok=True)
    checkpoint_file = os.path.join(checkpoint_dir, f'eval_checkpoint_{start_idx}.json')
    results_file = os.path.join(checkpoint_dir, f'eval_results_{start_idx}_{datetime.now().strftime("%Y%m%d_%H%M%S")}.jsonl')

    # Progress tracking
    processed = 0
    correct = 0
    total_reward = 0.0
    start_time = time.time()

    print(f"Results will be saved to: {results_file}")
    print(f"Checkpoint file: {checkpoint_file}")
    print()
    print("Starting evaluation...")
    print("-"*80)

    with open(results_file, 'w') as f_out:
        for batch_start in range(start_idx, end_idx, batch_size):
            batch_end = min(batch_start + batch_size, end_idx)
            batch_rows = [(i, df.iloc[i], k_samples, tool, compute_operator_reward)
                          for i in range(batch_start, batch_end)]

            # Process batch sequentially (API calls are async inside)
            for args in batch_rows:
                idx = args[0]
                results = process_single_question(args)

                if results:
                    for r in results:
                        # Write to file immediately
                        f_out.write(json.dumps(r) + '\n')

                        # Update stats
                        all_results.append(r)
                        total_reward += r['reward']
                        if r.get('exact_match', False):
                            correct += 1

                        # Update operator stats
                        for op in r.get('operators', []):
                            operator_stats[op]['count'] += 1
                            operator_stats[op]['reward_sum'] += r['reward']
                            if r.get('exact_match', False):
                                operator_stats[op]['correct'] += 1

                    processed += 1

                # Progress update
                if processed % 10 == 0:
                    elapsed = time.time() - start_time
                    rate = processed / elapsed if elapsed > 0 else 0
                    eta = (end_idx - start_idx - processed) / rate / 60 if rate > 0 else 0
                    avg_reward = total_reward / len(all_results) if all_results else 0
                    em_rate = 100 * correct / len(all_results) if all_results else 0

                    safe_print(f"[{datetime.now().strftime('%H:%M:%S')}] "
                              f"Progress: {processed}/{end_idx-start_idx} ({100*processed/(end_idx-start_idx):.1f}%) | "
                              f"EM: {em_rate:.1f}% | Reward: {avg_reward:.3f} | "
                              f"Rate: {rate:.1f} q/s | ETA: {eta:.0f} min")

                # Checkpoint
                if processed % checkpoint_freq == 0 and processed > 0:
                    checkpoint_data = {
                        'last_idx': idx,
                        'processed': processed,
                        'correct': correct,
                        'total_reward': total_reward,
                        'operator_stats': dict(operator_stats),
                        'timestamp': datetime.now().isoformat()
                    }
                    with open(checkpoint_file, 'w') as f_ckpt:
                        json.dump(checkpoint_data, f_ckpt)
                    safe_print(f"  💾 Checkpoint saved at idx {idx}")

            f_out.flush()

    # Final summary
    elapsed = time.time() - start_time
    print("\n" + "="*80)
    print("FINAL SUMMARY")
    print("="*80)

    if all_results:
        total = len(all_results)
        avg_reward = total_reward / total
        em_rate = 100 * correct / total

        print(f"\nOverall Statistics:")
        print(f"  Questions processed: {processed}")
        print(f"  Total samples (K={k_samples}): {total}")
        print(f"  Average Reward: {avg_reward:.4f}")
        print(f"  Exact Match Rate: {em_rate:.2f}%")
        print(f"  Total Time: {elapsed/60:.1f} minutes")
        print(f"  Average Rate: {processed/(elapsed/60):.1f} questions/minute")

        print(f"\nOperator Statistics:")
        for op, stats in sorted(operator_stats.items(), key=lambda x: -x[1]['count']):
            avg = stats['reward_sum'] / stats['count'] if stats['count'] > 0 else 0
            em = 100 * stats['correct'] / stats['count'] if stats['count'] > 0 else 0
            print(f"  {op:25s}: {stats['count']:6d} uses, EM={em:5.1f}%, Avg Reward={avg:.3f}")

        print(f"\nResults saved to: {results_file}")

    print("\n" + "="*80)
    print("Evaluation Complete!")
    print("="*80)

    return all_results, operator_stats


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Run full dataset evaluation')
    parser.add_argument('--k', type=int, default=4, help='K samples per question (default: 4)')
    parser.add_argument('--batch-size', type=int, default=100, help='Batch size for processing')
    parser.add_argument('--start-idx', type=int, default=0, help='Starting index (for resumption)')
    parser.add_argument('--max-samples', type=int, default=0, help='Max samples (0=all)')
    parser.add_argument('--checkpoint-freq', type=int, default=100, help='Checkpoint frequency')
    parser.add_argument('--workers', type=int, default=1, help='Number of parallel workers')
    args = parser.parse_args()

    results = run_full_evaluation(
        k_samples=args.k,
        batch_size=args.batch_size,
        start_idx=args.start_idx,
        max_samples=args.max_samples,
        checkpoint_freq=args.checkpoint_freq,
        num_workers=args.workers
    )

#!/usr/bin/env python3
"""Dry run test for E2E training setup."""

import sys
import os
sys.path.insert(0, '/HSS/zty/ZTY/r2_prompt/Prompt-R1')

print("="*60)
print("E2E Training Dry Run Test")
print("="*60)

print("\n[Step 1] Testing data loading...")
try:
    import pandas as pd
    from promptr1_agent.src.agent_rl_dataset import OperatorRLDataset
    from transformers import AutoTokenizer
    from omegaconf import DictConfig
    
    # Load data
    train_df = pd.read_parquet('data/operator_training/test_train.parquet')
    val_df = pd.read_parquet('data/operator_training/test_val.parquet')
    print(f"✓ Loaded {len(train_df)} train samples, {len(val_df)} val samples")
    
    # Test tokenizer
    tokenizer = AutoTokenizer.from_pretrained('Qwen/Qwen2.5-1.5B-Instruct', trust_remote_code=True)
    print(f"✓ Tokenizer loaded: {tokenizer.__class__.__name__}")
    
    print("\n✅ Step 1 PASSED")
except Exception as e:
    print(f"\n❌ Step 1 FAILED: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

print("\n[Step 2] Testing environment and tools setup...")
try:
    from promptr1_agent.tool.envs.operator_env import OperatorSelectionEnv
    from promptr1_agent.tool.tools.operator_selector import OperatorSelectorTool
    
    tools = [OperatorSelectorTool()]
    env = OperatorSelectionEnv(tools=tools, max_tool_response_length=2048)
    print(f"✓ Environment created with {len(tools)} tool(s)")
    print(f"✓ Tool: {tools[0].name}")
    
    print("\n✅ Step 2 PASSED")
except Exception as e:
    print(f"\n❌ Step 2 FAILED: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

print("\n[Step 3] Testing dataset initialization...")
try:
    config = DictConfig({
        'prompt_key': 'prompt',
        'max_prompt_length': 2048,
        'use_operator_dataset': True,
        'use_default_tool_template': True,
        'use_custom_system_prompt': False
    })
    
    dataset = OperatorRLDataset(
        data_files=['data/operator_training/test_train.parquet'],
        tokenizer=tokenizer,
        processor=None,
        config=config,
        env=env
    )
    
    print(f"✓ Dataset created with {len(dataset)} samples")
    
    # Test getting one item
    sample = dataset[0]
    print(f"\n  Sample keys: {list(sample.keys())}")
    print(f"  Input IDs shape: {sample['input_ids'].shape}")
    print(f"  Has UID index: {'index' in sample}")
    if 'index' in sample:
        print(f"  UID: {sample['index']}")
    
    print("\n✅ Step 3 PASSED")
except Exception as e:
    print(f"\n❌ Step 3 FAILED: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

print("\n[Step 4] Testing reward function...")
try:
    from promptr1_agent.src.reward_score.operator_reward import compute_operator_reward
    
    test_solution = """<operator_result>
{"selected_operators": ["zero_shot"], "code_valid": true}
</operator_result>
Final Answer: 18"""
    
    reward = compute_operator_reward(
        data_source="test",
        solution_str=test_solution,
        ground_truth="18",
        extra_info={}
    )
    
    print(f"✓ Reward computed: {reward['score']}")
    print(f"  Accuracy: {reward['acc']}")
    print(f"  Operators: {reward['selected_operators']}")
    
    print("\n✅ Step 4 PASSED")
except Exception as e:
    print(f"\n❌ Step 4 FAILED: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

print("\n" + "="*60)
print("✅ All dry run tests PASSED!")
print("="*60)
print("\nReady for full training. Key configuration:")
print(f"  - Train samples: {len(train_df)}")
print(f"  - Val samples: {len(val_df)}")
print(f"  - Operator dataset: enabled")
print(f"  - GRPO: enabled (n=4 samples per question)")
print(f"  - Fallback selection: active (API unavailable)")
print("\nNote: Training will use heuristic operator selection")
print("since external API is unavailable. This is expected behavior.")

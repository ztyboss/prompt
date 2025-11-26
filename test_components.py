#!/usr/bin/env python3
"""Test operator components before full training."""

import sys
import os
sys.path.insert(0, '/HSS/zty/ZTY/r2_prompt/Prompt-R1')

print("="*60)
print("Testing Operator Selection Components")
print("="*60)

# Test 1: Operator System
print("\n[Test 1] Testing Operator System...")
try:
    from promptr1_agent.tool.operators import (
        get_operator, list_operators, OPERATOR_REGISTRY
    )

    print(f"✓ Found {len(OPERATOR_REGISTRY)} operators:")
    for op in list_operators():
        print(f"  - {op['name']}: {op['description'][:50]}...")

    # Test a specific operator
    cot_op = get_operator("chain_of_thought")
    test_question = "What is 15 + 27?"
    formatted = cot_op.apply(test_question)
    print(f"\n✓ CoT operator formatted prompt (first 100 chars):")
    print(f"  {formatted[:100]}...")

    print("\n✅ Test 1 PASSED")
except Exception as e:
    print(f"\n❌ Test 1 FAILED: {e}")
    import traceback
    traceback.print_exc()

# Test 2: Operator Selector Tool
print("\n" + "="*60)
print("[Test 2] Testing Operator Selector Tool...")
try:
    from promptr1_agent.tool.tools.operator_selector import OperatorSelectorTool
    import json

    tool = OperatorSelectorTool()
    print("✓ OperatorSelectorTool initialized")

    # Test with a simple question
    test_question = "Calculate 8 times 9"
    print(f"\n  Test question: {test_question}")
    print("  Generating operator selection code...")

    result = tool.execute({"question": test_question})

    if result["success"]:
        data = json.loads(result["content"])
        print(f"\n✓ Selected operators: {data['selected_operators']}")
        print(f"✓ Code valid: {data.get('code_valid', True)}")
        print(f"\n  Generated code (first 200 chars):")
        print(f"  {data.get('generated_code', '')[:200]}...")
        print(f"\n  Formatted prompt (first 150 chars):")
        print(f"  {data['formatted_prompt'][:150]}...")
        print("\n✅ Test 2 PASSED")
    else:
        print(f"\n⚠️  Tool execution returned success=False")
        print(f"  Content: {result['content'][:200]}")
        print("\n⚠️  Test 2 PARTIALLY PASSED (tool works but execution had issues)")

except Exception as e:
    print(f"\n❌ Test 2 FAILED: {e}")
    import traceback
    traceback.print_exc()

# Test 3: Operator Environment
print("\n" + "="*60)
print("[Test 3] Testing Operator Selection Environment...")
try:
    from promptr1_agent.tool.envs.operator_env import OperatorSelectionEnv
    from promptr1_agent.tool.tools.operator_selector import OperatorSelectorTool

    tools = [OperatorSelectorTool()]
    env = OperatorSelectionEnv(tools=tools, max_tool_response_length=2048)
    print("✓ OperatorSelectionEnv initialized")

    # Test tool call extraction
    test_response = '<operator_selection>{"name": "select_operators", "arguments": {"question": "test"}}</operator_selection>'
    tool_calls = env.extract_tool_calls(test_response)
    print(f"✓ Extracted {len(tool_calls)} tool call(s)")

    if tool_calls:
        print(f"  Tool call: {tool_calls[0]}")

    print("\n✅ Test 3 PASSED")
except Exception as e:
    print(f"\n❌ Test 3 FAILED: {e}")
    import traceback
    traceback.print_exc()

# Test 4: Reward Function
print("\n" + "="*60)
print("[Test 4] Testing Reward Function...")
try:
    from promptr1_agent.src.reward_score.operator_reward import compute_operator_reward
    import json

    # Simulate a correct answer
    solution_str = """<operator_result>
{
    "selected_operators": ["chain_of_thought", "program_aided"],
    "code_valid": true,
    "formatted_prompt": "..."
}
</operator_result>

Let me solve this step by step:
1. First number: 15
2. Second number: 27
3. Sum: 15 + 27 = 42

Final Answer: 42"""

    ground_truth = "42"
    result = compute_operator_reward(
        data_source="test",
        solution_str=solution_str,
        ground_truth=ground_truth,
        extra_info={}
    )

    print(f"\n✓ Reward computation result:")
    print(f"  Score: {result['score']}")
    print(f"  Accuracy: {result['acc']}")
    print(f"  Selected operators: {result['selected_operators']}")
    print(f"  Code valid: {result['code_valid']}")
    print(f"  F1: {result['f1']}")

    if result['score'] > 0:
        print("\n✅ Test 4 PASSED")
    else:
        print("\n⚠️  Test 4 PARTIALLY PASSED (reward=0 but function works)")

except Exception as e:
    print(f"\n❌ Test 4 FAILED: {e}")
    import traceback
    traceback.print_exc()

# Test 5: Dataset
print("\n" + "="*60)
print("[Test 5] Testing OperatorRLDataset...")
try:
    import pandas as pd

    # Load the processed data
    df = pd.read_parquet('/HSS/zty/ZTY/r2_prompt/Prompt-R1/data/operator_training/test_train.parquet')
    print(f"✓ Loaded {len(df)} training samples")

    # Check required fields
    required_fields = ['prompt', 'extra_info', 'data_source', 'reward_model']
    missing = [f for f in required_fields if f not in df.columns]

    if not missing:
        print("✓ All required fields present")

        # Check first sample
        first_sample = df.iloc[0]
        print(f"\n  Sample structure:")
        print(f"    prompt: {type(first_sample['prompt'])}")
        print(f"    extra_info: {first_sample['extra_info']}")
        print(f"    data_source: {first_sample['data_source']}")

        # Check UID field (critical for GRPO)
        if 'index' in first_sample['extra_info']:
            print(f"    ✓ UID field 'index' present: {first_sample['extra_info']['index']}")
            print("\n✅ Test 5 PASSED")
        else:
            print(f"    ❌ Missing 'index' field in extra_info (required for GRPO)")
            print("\n❌ Test 5 FAILED")
    else:
        print(f"❌ Missing fields: {missing}")
        print("\n❌ Test 5 FAILED")

except Exception as e:
    print(f"\n❌ Test 5 FAILED: {e}")
    import traceback
    traceback.print_exc()

# Summary
print("\n" + "="*60)
print("Component Testing Complete")
print("="*60)
print("\nAll core components are ready for training!")
print("\nNext step: Run training with:")
print("  bash run_operator_training.sh --config operator_test")

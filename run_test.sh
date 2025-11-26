#!/bin/bash
# Operator Selection Meta-Learning Test Script
#
# Usage:
#   ./run_test.sh
#
# Before running, set your API credentials:
#   export OPENAI_API_KEY="your-api-key"
#   export OPENAI_BASE_URL="https://your-proxy.com/v1"  # Optional for proxy

set -e

cd /HSS/zty/ZTY/r2_prompt/Prompt-R1

echo "========================================"
echo "Operator Selection Meta-Learning Test"
echo "========================================"
echo ""

# Check API configuration
if [ -z "$OPENAI_API_KEY" ]; then
    echo "ERROR: OPENAI_API_KEY not set!"
    echo ""
    echo "Please configure your API:"
    echo ""
    echo "Option 1: Direct OpenAI (requires VPN)"
    echo "  export OPENAI_API_KEY='sk-xxx'"
    echo ""
    echo "Option 2: Use a proxy service (no VPN needed)"
    echo "  export OPENAI_BASE_URL='https://api.openai-sb.com/v1'"
    echo "  export OPENAI_API_KEY='your-proxy-key'"
    echo ""
    echo "Available proxy services:"
    echo "  - API2D: https://oa.api2d.net/v1"
    echo "  - OpenAI-SB: https://api.openai-sb.com/v1"
    echo "  - CloseAI: https://api.closeai-proxy.xyz/v1"
    exit 1
fi

echo "API Configuration:"
echo "  Base URL: ${OPENAI_BASE_URL:-https://api.openai.com/v1}"
echo "  API Key: ${OPENAI_API_KEY:0:10}..."
echo ""

# Run test
echo "Running operator selection test..."
echo ""

python3 << 'EOF'
import os
import sys
import json

# Add project to path
sys.path.insert(0, '/HSS/zty/ZTY/r2_prompt/Prompt-R1')

from promptr1_agent.tool.tools.operator_selector import OperatorSelectorTool

# Test questions from the dataset
test_questions = [
    {
        "question": "Janet's ducks lay 16 eggs per day. She eats three for breakfast every morning and bakes muffins for her friends every day with four. She sells the remainder at the farmers' market daily for $2 per fresh duck egg. How much in dollars does she make every day at the farmers' market?",
        "expected": "18",
        "type": "math (GSM8K style)"
    },
    {
        "question": "What is the capital of France?",
        "expected": "Paris",
        "type": "factual"
    },
    {
        "question": "Calculate the sum of all numbers from 1 to 100.",
        "expected": "5050",
        "type": "math"
    }
]

print("Initializing OperatorSelectorTool...")
tool = OperatorSelectorTool()
print(f"Using selector model: {tool.selector_model}")
print(f"Using executor model: {tool.executor_model}")
print()

results = []

for i, test in enumerate(test_questions, 1):
    print(f"{'='*60}")
    print(f"Test {i}: {test['type']}")
    print(f"{'='*60}")
    print(f"Question: {test['question'][:80]}..." if len(test['question']) > 80 else f"Question: {test['question']}")
    print(f"Expected: {test['expected']}")
    print()

    try:
        # Execute operator selection and get answer
        result = tool.execute({"question": test['question'], "execute_answer": True})
        data = json.loads(result["content"])

        print(f"Selected Operators: {data['selected_operators']}")
        print(f"Code Valid: {data['code_valid']}")
        print()
        print(f"Final Answer:")
        print("-" * 40)
        answer = data.get('final_answer', 'No answer')
        # Print first 500 chars
        print(answer[:500] + ("..." if len(answer) > 500 else ""))
        print()

        # Check if answer contains expected
        expected_lower = test['expected'].lower()
        answer_lower = answer.lower()
        correct = expected_lower in answer_lower
        print(f"Contains expected answer: {'YES' if correct else 'NO'}")

        results.append({
            "question_type": test['type'],
            "operators": data['selected_operators'],
            "correct": correct
        })

    except Exception as e:
        print(f"ERROR: {str(e)}")
        import traceback
        traceback.print_exc()
        results.append({
            "question_type": test['type'],
            "operators": [],
            "correct": False,
            "error": str(e)
        })

    print()

# Summary
print("="*60)
print("SUMMARY")
print("="*60)
print(f"Total tests: {len(results)}")
print(f"Correct: {sum(1 for r in results if r['correct'])}")
print(f"Accuracy: {sum(1 for r in results if r['correct']) / len(results) * 100:.1f}%")
print()
print("Operator usage:")
from collections import Counter
all_ops = [op for r in results for op in r.get('operators', [])]
for op, count in Counter(all_ops).most_common():
    print(f"  {op}: {count}")

EOF

echo ""
echo "Test completed!"

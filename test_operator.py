#!/usr/bin/env python3
"""Test script for operator selector with proxy support.

Usage:
    # Set environment variables for proxy (if needed):
    export OPENAI_BASE_URL="https://your-proxy.com/v1"
    export OPENAI_API_KEY="your-proxy-api-key"

    # Run test:
    python test_operator.py
"""

import os
import json

# Check if API is configured
api_key = os.getenv("OPENAI_API_KEY", "")
base_url = os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1")

print("=" * 60)
print("Operator Selector Test")
print("=" * 60)
print(f"API Base URL: {base_url}")
print(f"API Key Set: {'Yes' if api_key else 'No (please set OPENAI_API_KEY)'}")
print()

if not api_key:
    print("ERROR: Please set OPENAI_API_KEY environment variable")
    print()
    print("For servers without VPN, use a proxy service:")
    print("  export OPENAI_BASE_URL='https://api.openai-sb.com/v1'")
    print("  export OPENAI_API_KEY='your-proxy-key'")
    exit(1)

# Import after environment check
from promptr1_agent.tool.tools.operator_selector import OperatorSelectorTool

# Test questions
test_questions = [
    "Calculate 15 * 23 + 7",
    "Why is the sky blue?",
    "Write a Python function to check if a number is prime",
    "What is the capital of France?"
]

def test_operator_selector():
    """Test the operator selector tool."""
    tool = OperatorSelectorTool()

    for i, question in enumerate(test_questions, 1):
        print(f"\n{'='*60}")
        print(f"Test {i}: {question[:50]}..." if len(question) > 50 else f"Test {i}: {question}")
        print("="*60)

        try:
            # Test with execute_answer=False first (just operator selection)
            result = tool.execute({"question": question, "execute_answer": False})
            data = json.loads(result["content"])

            print(f"\nSelected Operators: {data['selected_operators']}")
            print(f"Code Valid: {data['code_valid']}")
            print(f"\nFormatted Prompt Preview:")
            print("-" * 40)
            preview = data['formatted_prompt'][:500]
            print(preview + ("..." if len(data['formatted_prompt']) > 500 else ""))

            # Now test with execution
            print(f"\n>>> Executing with large model...")
            result_with_answer = tool.execute({"question": question, "execute_answer": True})
            data_with_answer = json.loads(result_with_answer["content"])

            print(f"\nFinal Answer:")
            print("-" * 40)
            answer = data_with_answer.get('final_answer', 'No answer')
            print(answer[:500] + ("..." if len(answer) > 500 else ""))

        except Exception as e:
            print(f"Error: {str(e)}")
            import traceback
            traceback.print_exc()

if __name__ == "__main__":
    test_operator_selector()
    print("\n" + "="*60)
    print("Test completed!")
    print("="*60)

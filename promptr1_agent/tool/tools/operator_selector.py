"""Operator Selector Tool for meta-learning prompt optimization.

This tool uses an LLM to generate Python code that selects the best
prompt operators for a given question, then applies those operators
to create an optimized prompt.
"""

import json
import asyncio
from typing import Dict, List, Any, Optional
from openai import AsyncOpenAI

from promptr1_agent.tool.base import BaseTool
from promptr1_agent.tool.operators import OPERATOR_REGISTRY, get_operator, list_operators


# Configuration for the meta-selector LLM
import os

# API Configuration - Support proxy endpoints for servers without VPN
# Set these environment variables to use a proxy:
#   OPENAI_API_KEY: Your API key (or proxy API key)
#   OPENAI_BASE_URL: Proxy endpoint (e.g., https://api.openai-sb.com/v1)
API_KEY = os.getenv("OPENAI_API_KEY", os.getenv("ANTHROPIC_API_KEY", ""))
BASE_URL = os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1")

# Model configuration
SELECTOR_MODEL = os.getenv("SELECTOR_MODEL", "gpt-4o-mini")  # Small model for code generation
EXECUTOR_MODEL = os.getenv("EXECUTOR_MODEL", "gpt-4o-mini")  # Large model for solving


class OperatorSelectorTool(BaseTool):
    """Tool that generates code to select and apply prompt operators."""

    name = "select_operators"
    description = "Analyze the question and select the best prompt optimization operators to use"
    parameters = {
        "type": "object",
        "properties": {
            "question": {
                "type": "string",
                "description": "The question that needs to be solved"
            }
        },
        "required": ["question"]
    }

    def __init__(self):
        super().__init__()
        self.client = AsyncOpenAI(api_key=API_KEY, base_url=BASE_URL)
        self.selector_model = SELECTOR_MODEL
        self.executor_model = EXECUTOR_MODEL

        # Build operator descriptions for the system prompt
        operators = list_operators()
        self.operator_list = "\n".join([
            f"- {op['name']}: {op['description']}"
            for op in operators
        ])

    def execute(self, args: Dict) -> Dict[str, Any]:
        """Execute operator selection synchronously."""
        return asyncio.run(self._execute_async(args))

    async def _execute_async(self, args: Dict) -> Dict[str, Any]:
        """Execute operator selection asynchronously.

        Args:
            args: Dict with 'question' key and optional 'conversation_messages'

        Returns:
            Dict with 'content' (JSON string) and 'success' (bool)
        """
        try:
            question = args["question"]
            conversation_messages = args.get("conversation_messages", [])

            # System prompt that instructs the LLM to generate code
            system_prompt = f"""You are an expert in prompt engineering and meta-learning. Your task is to write Python code that intelligently selects the best prompt operators for a given question.

Available operators:
{self.operator_list}

Your code should:
1. Analyze the question type, complexity, and requirements
2. Select 1-3 operators that would work best together
3. Return a list of operator names in order of application

Write a function `select_operators(question: str) -> List[str]` that implements your strategy, then call it and store the result in a variable named `selected`.

Examples of good strategies:

```python
def select_operators(question: str) -> List[str]:
    q_lower = question.lower()
    words = question.split()

    # Math/calculation problems
    if any(word in q_lower for word in ['calculate', 'compute', 'sum', 'multiply', 'divide']):
        return ["chain_of_thought", "program_aided"]

    # Complex multi-step reasoning
    elif len(words) > 50 or 'explain' in q_lower or 'why' in q_lower:
        return ["meta_prompting", "chain_of_thought"]

    # Multi-hop or requires breaking down
    elif any(word in q_lower for word in ['first', 'then', 'after that', 'complex']):
        return ["self_ask", "chain_of_thought"]

    # Simple factual questions
    else:
        return ["zero_shot"]

selected = select_operators(question)
```

Respond ONLY with Python code. Do not include explanations or markdown formatting."""

            # Build messages
            messages = [{"role": "system", "content": system_prompt}]
            if conversation_messages:
                messages.extend(conversation_messages)
            messages.append({
                "role": "user",
                "content": f"Write code to select the best operators for this question:\n\n{question}"
            })

            # Call LLM to generate code
            response = await self.client.chat.completions.create(
                model=self.selector_model,
                messages=messages,
                temperature=0.7,
                max_tokens=1024
            )

            code = response.choices[0].message.content.strip()

            # Extract code from markdown if present
            if "```python" in code:
                code = code.split("```python")[1].split("```")[0].strip()
            elif "```" in code:
                code = code.split("```")[1].split("```")[0].strip()

            # Execute code safely with restricted builtins
            safe_builtins = {
                # Only allow safe built-in functions
                'len': len,
                'str': str,
                'list': list,
                'dict': dict,
                'any': any,
                'all': all,
                'sum': sum,
                'min': min,
                'max': max,
                'range': range,
                'enumerate': enumerate,
                'zip': zip,
                'sorted': sorted,
                'abs': abs,
                'int': int,
                'float': float,
                'bool': bool,
                'set': set,
                'tuple': tuple,
            }

            local_vars = {"question": question, "List": list}

            try:
                exec(code, {"__builtins__": safe_builtins}, local_vars)
            except Exception as exec_error:
                # If code execution fails, fall back to simple heuristic
                print(f"Code execution error: {exec_error}")
                operator_names = self._fallback_selection(question)
                code_valid = False
            else:
                # Get selected operators from code
                if "selected" in local_vars:
                    operator_names = local_vars["selected"]
                elif "select_operators" in local_vars:
                    operator_names = local_vars["select_operators"](question)
                else:
                    # Fallback if no expected variable found
                    operator_names = self._fallback_selection(question)
                    code_valid = False
                code_valid = True

            # Validate operator names
            operator_names = [op for op in operator_names if op in OPERATOR_REGISTRY]
            if not operator_names:
                operator_names = ["zero_shot"]

            # Apply operators in sequence
            formatted_prompt = question
            for op_name in operator_names:
                operator = get_operator(op_name)
                formatted_prompt = operator.apply(formatted_prompt, context="")

            # Execute the formatted prompt with the large model to get the answer
            execute_answer = args.get("execute_answer", True)
            final_answer = ""

            if execute_answer:
                final_answer = await self._execute_with_large_model(formatted_prompt)

            # Return result
            result = {
                "generated_code": code,
                "selected_operators": operator_names,
                "formatted_prompt": formatted_prompt,
                "code_valid": code_valid if 'code_valid' in locals() else True,
                "final_answer": final_answer
            }

            return {"content": json.dumps(result), "success": True}

        except Exception as e:
            # Return error
            error_result = {
                "error": str(e),
                "generated_code": "",
                "selected_operators": ["zero_shot"],
                "formatted_prompt": f"Question: {args.get('question', '')}\nAnswer:",
                "code_valid": False,
                "final_answer": ""
            }
            return {"content": json.dumps(error_result), "success": False}

    async def _execute_with_large_model(self, formatted_prompt: str) -> str:
        """Execute the formatted prompt with the large model to get the answer.

        Args:
            formatted_prompt: The optimized prompt to execute

        Returns:
            The model's answer string
        """
        try:
            response = await self.client.chat.completions.create(
                model=self.executor_model,
                messages=[{"role": "user", "content": formatted_prompt}],
                temperature=0.0,  # Use greedy decoding for consistent answers
                max_tokens=2048
            )
            return response.choices[0].message.content.strip()
        except Exception as e:
            return f"Error executing prompt: {str(e)}"

    def _fallback_selection(self, question: str) -> List[str]:
        """Simple heuristic fallback for operator selection.

        Args:
            question: The question string

        Returns:
            List of operator names
        """
        q_lower = question.lower()

        # Math problems
        if any(word in q_lower for word in ['calculate', 'compute', 'sum', 'product', 'divide', 'math']):
            return ["chain_of_thought", "program_aided"]

        # Long complex questions
        elif len(question.split()) > 40:
            return ["meta_prompting", "chain_of_thought"]

        # Questions with "why" or "how"
        elif any(word in q_lower for word in ['why', 'how', 'explain']):
            return ["chain_of_thought"]

        # Default
        else:
            return ["zero_shot"]

    async def _batch_execute_async(self, args_list: List[Dict]) -> List[Dict[str, Any]]:
        """Execute batch of operator selections concurrently.

        Args:
            args_list: List of argument dicts

        Returns:
            List of result dicts
        """
        tasks = [self._execute_async(args) for args in args_list]
        return await asyncio.gather(*tasks, return_exceptions=False)

    def batch_execute(self, args_list: List[Dict]) -> List[Dict[str, Any]]:
        """Execute batch of operator selections.

        Args:
            args_list: List of argument dicts

        Returns:
            List of result dicts
        """
        return asyncio.run(self._batch_execute_async(args_list))

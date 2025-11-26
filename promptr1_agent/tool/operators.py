"""Prompt operators for meta-learning framework.

This module defines various prompt engineering operators that can be
applied to questions to format them with different reasoning strategies.
"""

from typing import Dict, List, Callable, Optional


class PromptOperator:
    """Base class for prompt operators."""

    def __init__(self, name: str, description: str):
        self.name = name
        self.description = description

    def apply(self, question: str, context: str = "") -> str:
        """Apply operator to format the prompt.

        Args:
            question: The question to be formatted
            context: Optional context or additional information

        Returns:
            Formatted prompt string
        """
        raise NotImplementedError


class ZeroShotOperator(PromptOperator):
    """Zero-shot prompting: directly answer without examples."""

    def __init__(self):
        super().__init__(
            "zero_shot",
            "Directly answer the question without examples or special formatting"
        )

    def apply(self, question: str, context: str = "") -> str:
        prompt = f"{context}\n\n" if context else ""
        prompt += f"Question: {question}\nAnswer:"
        return prompt


class FewShotOperator(PromptOperator):
    """Few-shot prompting: use examples to guide reasoning."""

    def __init__(self, examples: Optional[List[Dict[str, str]]] = None):
        super().__init__(
            "few_shot",
            "Use few-shot examples to guide reasoning and answer format"
        )
        # Default examples for common question types
        self.examples = examples or [
            {
                "question": "What is the capital of France?",
                "answer": "The capital of France is Paris."
            },
            {
                "question": "Calculate 15 + 27.",
                "answer": "15 + 27 = 42"
            }
        ]

    def apply(self, question: str, context: str = "") -> str:
        prompt = f"{context}\n\n" if context else ""
        examples_text = "\n\n".join([
            f"Question: {ex['question']}\nAnswer: {ex['answer']}"
            for ex in self.examples
        ])
        prompt += f"{examples_text}\n\nQuestion: {question}\nAnswer:"
        return prompt


class CoTOperator(PromptOperator):
    """Chain-of-Thought prompting: step-by-step reasoning."""

    def __init__(self):
        super().__init__(
            "chain_of_thought",
            "Use step-by-step reasoning with 'Let's think step by step' prompt"
        )

    def apply(self, question: str, context: str = "") -> str:
        prompt = f"{context}\n\n" if context else ""
        prompt += f"Question: {question}\n\nLet's think step by step:\n"
        return prompt


class ReActOperator(PromptOperator):
    """ReAct prompting: Reason + Act pattern."""

    def __init__(self):
        super().__init__(
            "react",
            "Use ReAct pattern with Thought -> Action -> Observation loop"
        )

    def apply(self, question: str, context: str = "") -> str:
        prompt = f"{context}\n\n" if context else ""
        prompt += f"""Question: {question}

Solve this problem using the following format:
Thought: [your reasoning about what to do]
Action: [the action to take]
Observation: [what you learn from the action]
... (repeat Thought/Action/Observation as needed)
Thought: I now know the final answer
Final Answer: [your final answer]

Thought:"""
        return prompt


class SelfAskOperator(PromptOperator):
    """Self-Ask prompting: break down into sub-questions."""

    def __init__(self):
        super().__init__(
            "self_ask",
            "Break down complex questions into sub-questions and answer each"
        )

    def apply(self, question: str, context: str = "") -> str:
        prompt = f"{context}\n\n" if context else ""
        prompt += f"""Question: {question}

Break this down into sub-questions and answer each:

Are follow up questions needed here? [Yes/No]
Follow up: [sub-question]
Intermediate answer: [answer to sub-question]
... (repeat as needed)
So the final answer is: [your final answer]

Are follow up questions needed here?"""
        return prompt


class PALOperator(PromptOperator):
    """Program-Aided Language (PAL) prompting: generate code."""

    def __init__(self):
        super().__init__(
            "program_aided",
            "Generate Python code to solve the problem programmatically"
        )

    def apply(self, question: str, context: str = "") -> str:
        prompt = f"{context}\n\n" if context else ""
        prompt += f"""Question: {question}

Write Python code to solve this problem:
```python
# Let's solve this step by step
"""
        return prompt


class PlanAndSolveOperator(PromptOperator):
    """Plan-and-Solve prompting: create plan then execute."""

    def __init__(self):
        super().__init__(
            "plan_and_solve",
            "First create a detailed plan, then execute it step by step"
        )

    def apply(self, question: str, context: str = "") -> str:
        prompt = f"{context}\n\n" if context else ""
        prompt += f"""Question: {question}

Let's devise a plan and then solve it:

Plan:
1. [first step]
2. [second step]
3. [additional steps as needed]

Now let's execute the plan:

Step 1:"""
        return prompt


class MetaPromptingOperator(PromptOperator):
    """Meta-prompting: reflect on approach before solving."""

    def __init__(self):
        super().__init__(
            "meta_prompting",
            "Use meta-cognitive prompting to reflect on problem type and approach"
        )

    def apply(self, question: str, context: str = "") -> str:
        prompt = f"{context}\n\n" if context else ""
        prompt += f"""Question: {question}

Before answering, let's analyze:
1. What type of problem is this?
2. What approach or strategy would work best?
3. What are potential pitfalls to avoid?

Analysis:
Type:
Best approach:
Pitfalls:

Now let's solve it:
"""
        return prompt


# Registry of all available operators
OPERATOR_REGISTRY = {
    "zero_shot": ZeroShotOperator(),
    "few_shot": FewShotOperator,  # Callable to allow custom examples
    "chain_of_thought": CoTOperator(),
    "react": ReActOperator(),
    "self_ask": SelfAskOperator(),
    "program_aided": PALOperator(),
    "plan_and_solve": PlanAndSolveOperator(),
    "meta_prompting": MetaPromptingOperator(),
}


def get_operator(name: str, **kwargs) -> PromptOperator:
    """Get operator by name with optional initialization kwargs.

    Args:
        name: Name of the operator
        **kwargs: Optional keyword arguments for operator initialization

    Returns:
        PromptOperator instance

    Raises:
        ValueError: If operator name is not recognized
    """
    if name not in OPERATOR_REGISTRY:
        raise ValueError(
            f"Unknown operator: {name}. "
            f"Available operators: {', '.join(OPERATOR_REGISTRY.keys())}"
        )

    op = OPERATOR_REGISTRY[name]

    # For operators that need initialization (like FewShotOperator)
    if callable(op) and not isinstance(op, PromptOperator):
        return op(**kwargs)

    return op


def list_operators() -> List[Dict[str, str]]:
    """Get list of all available operators with descriptions.

    Returns:
        List of dicts with 'name' and 'description' keys
    """
    operators = []
    for name, op in OPERATOR_REGISTRY.items():
        if isinstance(op, PromptOperator):
            operators.append({"name": name, "description": op.description})
        else:
            # For callable factories, instantiate with defaults
            instance = op()
            operators.append({"name": name, "description": instance.description})
    return operators

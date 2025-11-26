# Operator Selection Meta-Learning Framework

## Overview

This framework implements a meta-learning system where a small language model learns to **generate Python code** that selects and combines optimal prompt engineering operators for any given question. The model is trained using GRPO (Group Relative Policy Optimization) to discover which operator strategies work best for different question types.

### Key Innovation

Instead of learning to solve questions directly, the model learns to:
1. Analyze the question
2. Generate Python code to select appropriate operators
3. Apply selected operators (Zero-shot, Few-shot, CoT, ReAct, etc.) to format the prompt
4. Use the optimized prompt to solve the question

This enables **meta-level learning** where the model discovers generalizable prompt engineering strategies.

## Architecture

```
Question → Small Model (Policy) → Generated Code → Operator Selection → Formatted Prompt → Large Model → Answer
                                                                                                ↓
                                                                                             Reward
                                                                                                ↓
                                                                                        GRPO Update
```

### Components

1. **Operators** (`promptr1_agent/tool/operators.py`)
   - 8 prompt engineering strategies:
     - `zero_shot`: Direct answering
     - `few_shot`: Example-based guidance
     - `chain_of_thought`: Step-by-step reasoning
     - `react`: Thought-Action-Observation loop
     - `self_ask`: Breaking into sub-questions
     - `program_aided`: Code generation
     - `plan_and_solve`: Planning then execution
     - `meta_prompting`: Meta-cognitive reflection

2. **OperatorSelectorTool** (`promptr1_agent/tool/tools/operator_selector.py`)
   - Uses GPT-4o-mini to generate Python code for operator selection
   - Executes code safely with restricted builtins
   - Applies selected operators sequentially
   - Returns formatted prompt

3. **OperatorSelectionEnv** (`promptr1_agent/tool/envs/operator_env.py`)
   - Manages interaction between policy model and operator selector
   - Handles batch processing for efficiency
   - Formats tool calls and responses

4. **OperatorRLDataset** (`promptr1_agent/src/agent_rl_dataset.py`)
   - Formats prompts with meta-learning instructions
   - Includes UID for GRPO grouping

5. **Operator Reward Function** (`promptr1_agent/src/reward_score/operator_reward.py`)
   - Computes 0/1 rewards based on answer correctness
   - Tracks operator selection validity
   - Provides F1 scores and partial credit

## Installation

```bash
# Install dependencies (if not already installed)
pip install torch transformers openai pandas pyarrow tqdm

# Install veRL framework
cd verl
pip install -e .
cd ..

# Set up environment
export PYTHONPATH="${PYTHONPATH}:$(pwd)"
```

## Data Preparation

### Format Requirements

Training data must include:
- Question/prompt
- Ground truth answer(s)
- Unique index (UID) for GRPO grouping

### Preprocessing Script

```bash
# Process GSM8K format
python process_operator_data.py \
    --input data/gsm8k_train.json \
    --output data/operator_training/train.parquet \
    --data-source gsm8k \
    --format gsm8k

# Process generic Q&A format
python process_operator_data.py \
    --input data/questions.json \
    --output data/operator_training/train.parquet \
    --data-source custom \
    --format generic \
    --question-key question \
    --answer-key answer
```

### Expected Input Format

```json
[
  {
    "question": "Calculate the sum of all even numbers from 1 to 100",
    "answer": "2550"
  },
  {
    "question": "What is the capital of France?",
    "answer": ["Paris", "paris"]
  }
]
```

### Output Format (Parquet)

```python
{
    "prompt": [{"role": "user", "content": "Calculate..."}],
    "extra_info": {
        "index": 0,  # CRITICAL for GRPO
        "ground_truth": "2550"
    },
    "data_source": "math",
    "reward_model": {
        "style": "rule",
        "ground_truth": ["2550"]
    },
    "ability": "math_reasoning"
}
```

## Training

### Basic Training

```bash
bash run_operator_training.sh \
    --train-data ~/data/operator_training/train.parquet \
    --val-data ~/data/operator_training/val.parquet
```

### Advanced Configuration

```bash
bash run_operator_training.sh \
    --model ~/models/Qwen2.5-1.5B-Instruct \
    --train-data ~/data/operator_training/train.parquet \
    --val-data ~/data/operator_training/val.parquet \
    --n-samples 4 \
    --batch-size 256 \
    --lr 5e-6 \
    --epochs 20 \
    --gpus 8 \
    --exp-name math_operator_learning
```

### Key Training Parameters

- `--n-samples N`: Number of operator combinations to sample per question (K in GRPO)
  - Default: 4
  - Higher values provide more diverse training signal but increase compute

- `--batch-size SIZE`: Base batch size before multiplication by K
  - Effective batch size = SIZE × n-samples
  - Default: 256 (effective: 1024 with n-samples=4)

- `--lr RATE`: Learning rate
  - Default: 5e-6
  - Start conservative for meta-learning

## Training Process

### GRPO Training Loop

For each question:
1. **Sample K operator combinations** (e.g., K=4)
   - Model generates K different code snippets
   - Each selects different operator strategies

2. **Execute each combination**
   - Code runs to select operators
   - Operators format the prompt
   - Large model answers using formatted prompt

3. **Compute rewards**
   - Check answer correctness (0/1)
   - Validate code execution

4. **GRPO advantage estimation**
   - Group by question UID
   - Compute mean and std across K samples
   - Normalize: advantage = (reward - mean) / std

5. **Policy update**
   - PPO-style gradient step
   - Model learns which operators lead to higher rewards

### Example Training Output

```
Epoch 1/20:
  Question: "Calculate 15 * 23"
  Sample 1: ["chain_of_thought", "program_aided"] → Correct (reward=1.0)
  Sample 2: ["zero_shot"] → Wrong (reward=0.0)
  Sample 3: ["meta_prompting", "chain_of_thought"] → Correct (reward=1.0)
  Sample 4: ["few_shot"] → Wrong (reward=0.0)

  GRPO: Advantages = [+0.5, -0.5, +0.5, -0.5]
  Update: Increase probability of samples 1 & 3
```

## Inference

After training, the model can select operators for new questions:

```python
from promptr1_agent.tool.tools.operator_selector import OperatorSelectorTool
from promptr1_agent.tool.operators import get_operator
import json

# Initialize tool
selector = OperatorSelectorTool()

# Test question
question = "What is the sum of prime numbers between 1 and 20?"

# Get operator selection
result = selector.execute({"question": question})
result_data = json.loads(result["content"])

print("Generated Code:")
print(result_data["generated_code"])
print("\nSelected Operators:", result_data["selected_operators"])
print("\nFormatted Prompt:")
print(result_data["formatted_prompt"])
```

## Configuration Files

### Main Config: `operator_trainer.yaml`

Key settings:
```yaml
data:
  use_operator_dataset: True  # Enable operator mode
  train_batch_size: 256       # Base batch size

actor_rollout_ref:
  rollout:
    n: 4                      # K samples per question
    temperature: 0.7          # Higher for diversity

algorithm:
  adv_estimator: grpo         # Use GRPO
  norm_adv_by_std_in_grpo: True  # Normalize advantages

tool:
  tools: ['select_operators']  # Operator selector
  env: operator                # Operator environment

custom_reward_function:
  path: promptr1_agent/src/reward_score/operator_reward.py
  name: compute_operator_reward
```

## Expected Learning Outcomes

After training, the model learns patterns like:

```python
def select_operators(question: str) -> List[str]:
    q_lower = question.lower()

    # Math problems → CoT + PAL
    if any(word in q_lower for word in ['calculate', 'sum', 'product']):
        return ["chain_of_thought", "program_aided"]

    # Complex reasoning → Meta + Self-Ask
    elif len(question.split()) > 50:
        return ["meta_prompting", "self_ask", "chain_of_thought"]

    # Simple factual → Zero-shot
    else:
        return ["zero_shot"]
```

## Monitoring

### WandB Logging

The framework logs:
- Operator selection frequency
- Reward by operator combination
- Code validity rate
- Answer accuracy (EM, F1)
- Training loss and KL divergence

### Key Metrics

- **Accuracy**: Percentage of correct answers
- **Code Valid Rate**: Percentage of valid generated code
- **Operator Diversity**: Entropy of operator selection distribution
- **F1 Score**: Token-level overlap with ground truth

## Troubleshooting

### Issue: All samples select same operators

**Solution**: Increase temperature or entropy coefficient
```yaml
actor_rollout_ref:
  rollout:
    temperature: 0.9  # Increase from 0.7
  actor:
    entropy_coeff: 0.02  # Increase from 0.01
```

### Issue: Code execution failures

**Solution**: The framework has fallback mechanisms, but you can:
1. Check OperatorSelectorTool's `_fallback_selection` heuristics
2. Adjust system prompt to generate simpler code
3. Add more examples to the system prompt

### Issue: Low rewards

**Solution**:
1. Check ground truth format matches model output
2. Verify reward function in `operator_reward.py`
3. Enable partial credit (F1 scores already included)

### Issue: GRPO not working

**Solution**: Verify:
1. `data.use_operator_dataset: True`
2. `algorithm.adv_estimator: grpo`
3. `actor_rollout_ref.rollout.n > 1`
4. Dataset includes `extra_info.index` field

## Advanced Usage

### Adding Custom Operators

```python
# In promptr1_agent/tool/operators.py

class CustomOperator(PromptOperator):
    def __init__(self):
        super().__init__(
            "custom_strategy",
            "Description of your custom strategy"
        )

    def apply(self, question: str, context: str = "") -> str:
        # Your formatting logic
        return formatted_prompt

# Register
OPERATOR_REGISTRY["custom_strategy"] = CustomOperator()
```

### Custom Reward Functions

Modify `operator_reward.py` or create your own:

```python
def custom_reward(data_source, solution_str, ground_truth, extra_info):
    # Your reward logic
    return {
        "score": 1.0 if correct else 0.0,
        "custom_metric": value,
        # ...
    }
```

Update config:
```yaml
custom_reward_function:
  path: path/to/your/reward.py
  name: custom_reward
```

## Citation

If you use this framework, please cite:

```bibtex
@article{prompt-r1-operators,
  title={Meta-Learning for Prompt Operator Selection via GRPO},
  author={Your Name},
  year={2024}
}
```

## License

Same as Prompt-R1 base framework (Apache 2.0)

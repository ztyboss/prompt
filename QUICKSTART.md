# Quick Start: Operator Selection Meta-Learning

Get started with operator selection training in 5 minutes!

## Prerequisites

```bash
# 1. Install dependencies (if not already done)
pip install torch transformers openai pandas pyarrow tqdm

# 2. Set up Prompt-R1
cd /HSS/zty/ZTY/r2_prompt/Prompt-R1
export PYTHONPATH="${PYTHONPATH}:$(pwd)"

# 3. Install veRL
cd verl && pip install -e . && cd ..
```

## Step 1: Prepare Your Data (2 minutes)

### Option A: Use Existing Data
If you have training data in JSON format:

```bash
python process_operator_data.py \
    --input /path/to/your/questions.json \
    --output ~/data/operator_training/train.parquet \
    --data-source custom \
    --format generic \
    --question-key question \
    --answer-key answer
```

### Option B: Quick Test with Sample Data
Create a small test dataset:

```bash
cat > test_questions.json <<EOF
[
  {"question": "What is 15 + 27?", "answer": "42"},
  {"question": "Calculate 8 × 9", "answer": "72"},
  {"question": "What is the capital of Japan?", "answer": "Tokyo"},
  {"question": "Solve: 100 ÷ 4", "answer": "25"}
]
EOF

python process_operator_data.py \
    --input test_questions.json \
    --output ~/data/operator_training/test.parquet \
    --data-source test \
    --format generic
```

## Step 2: Configure Your Model (30 seconds)

Edit `promptr1_agent/src/config/operator_trainer.yaml` if needed:

```yaml
actor_rollout_ref:
  model:
    path: ~/models/Qwen2.5-1.5B-Instruct  # Change to your model path
```

Or override via command line (see Step 3).

## Step 3: Launch Training (1 minute)

### Basic Training

```bash
bash run_operator_training.sh \
    --train-data ~/data/operator_training/train.parquet \
    --val-data ~/data/operator_training/val.parquet
```

### Quick Test Run (Recommended First)

For a quick test with the sample data:

```bash
bash run_operator_training.sh \
    --train-data ~/data/operator_training/test.parquet \
    --val-data ~/data/operator_training/test.parquet \
    --model ~/models/Qwen2.5-1.5B-Instruct \
    --n-samples 2 \
    --batch-size 2 \
    --epochs 2 \
    --gpus 1 \
    --exp-name quick_test
```

### Full Training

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
    --exp-name my_experiment
```

## Step 4: Monitor Training (Ongoing)

### Console Output
Watch the console for:
- Reward statistics
- Operator selection frequency
- Code validity rate
- Training loss

### WandB Dashboard
If WandB is configured:
```
https://wandb.ai/<your-entity>/operator_meta_learning/runs/<run-id>
```

## Step 5: Test Your Trained Model (1 minute)

After training, test operator selection:

```python
from promptr1_agent.tool.tools.operator_selector import OperatorSelectorTool
import json

# Initialize tool
tool = OperatorSelectorTool()

# Test questions
test_questions = [
    "Calculate the sum of all even numbers from 1 to 100",
    "What is the capital of France?",
    "Write a function to check if a number is prime"
]

for q in test_questions:
    result = tool.execute({"question": q})
    data = json.loads(result["content"])

    print(f"\nQuestion: {q}")
    print(f"Selected Operators: {data['selected_operators']}")
    print(f"Generated Code:\n{data['generated_code'][:200]}...")
```

## What to Expect

### During Training
```
Epoch 1/20:
  Batch 1/10: avg_reward=0.45, code_valid=0.95
  Batch 2/10: avg_reward=0.52, code_valid=0.93
  ...
  Validation: accuracy=0.58, f1=0.62

Epoch 2/20:
  Batch 1/10: avg_reward=0.61, code_valid=0.97
  ...
```

### Expected Learning
By epoch 10-15, you should see:
- Math questions → CoT + Program-Aided
- Simple factual → Zero-shot
- Complex reasoning → Meta-prompting + Self-Ask
- Code problems → Program-Aided or ReAct

## Troubleshooting

### Error: "Tool not found"
```bash
# Make sure PYTHONPATH is set
export PYTHONPATH="${PYTHONPATH}:$(pwd)"
```

### Error: "No such file: operator_trainer.yaml"
```bash
# Run from Prompt-R1 root directory
cd /HSS/zty/ZTY/r2_prompt/Prompt-R1
```

### Error: "CUDA out of memory"
```bash
# Reduce batch size or token length
bash run_operator_training.sh \
    --batch-size 128 \
    --n-samples 2 \
    # ... other args
```

### Warning: "Code execution failed"
This is normal for early training. The system has fallback mechanisms.
Code validity should improve to >90% by epoch 5-10.

## Next Steps

1. **Experiment with Operators**: Add custom operators in `operators.py`
2. **Tune Hyperparameters**: Adjust learning rate, temperature, K samples
3. **Try Different Models**: Test with Llama, Phi, or other small models
4. **Add More Data**: Expand training set for better generalization
5. **Read Full Docs**: See `OPERATOR_README.md` for advanced usage

## Key Files Reference

| File | Purpose |
|------|---------|
| `run_operator_training.sh` | Launch training |
| `process_operator_data.py` | Prepare data |
| `operator_trainer.yaml` | Training config |
| `OPERATOR_README.md` | Full documentation |
| `IMPLEMENTATION_SUMMARY.md` | Technical details |

## Need Help?

Check these resources:
1. **Full Documentation**: `OPERATOR_README.md`
2. **Implementation Details**: `IMPLEMENTATION_SUMMARY.md`
3. **Example Operators**: `promptr1_agent/tool/operators.py`
4. **Reward Function**: `promptr1_agent/src/reward_score/operator_reward.py`

---

**Happy Meta-Learning! 🚀**

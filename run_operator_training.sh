#!/bin/bash
# Launch script for operator selection meta-learning training
# This script starts the GRPO-based training where a small model learns
# to generate code that selects optimal prompt operators

set -e

# Configuration
CONFIG_NAME="operator_trainer"
OVERRIDES=""

# Parse command line arguments
while [[ $# -gt 0 ]]; do
    case $1 in
        --config)
            CONFIG_NAME="$2"
            shift 2
            ;;
        --model)
            OVERRIDES="$OVERRIDES actor_rollout_ref.model.path=$2"
            shift 2
            ;;
        --train-data)
            OVERRIDES="$OVERRIDES data.train_files=$2"
            shift 2
            ;;
        --val-data)
            OVERRIDES="$OVERRIDES data.val_files=$2"
            shift 2
            ;;
        --n-samples)
            OVERRIDES="$OVERRIDES actor_rollout_ref.rollout.n=$2"
            shift 2
            ;;
        --batch-size)
            OVERRIDES="$OVERRIDES data.train_batch_size=$2"
            shift 2
            ;;
        --lr)
            OVERRIDES="$OVERRIDES actor_rollout_ref.actor.optim.lr=$2"
            shift 2
            ;;
        --epochs)
            OVERRIDES="$OVERRIDES trainer.total_epochs=$2"
            shift 2
            ;;
        --gpus)
            OVERRIDES="$OVERRIDES trainer.n_gpus_per_node=$2"
            shift 2
            ;;
        --exp-name)
            OVERRIDES="$OVERRIDES trainer.experiment_name=$2"
            shift 2
            ;;
        *)
            echo "Unknown argument: $1"
            echo "Usage: $0 [options]"
            echo "Options:"
            echo "  --config CONFIG_NAME      Config file name (default: operator_trainer)"
            echo "  --model MODEL_PATH        Path to model"
            echo "  --train-data PATH         Path to training data parquet file"
            echo "  --val-data PATH           Path to validation data parquet file"
            echo "  --n-samples N             Number of operator combinations to sample per question (default: 4)"
            echo "  --batch-size SIZE         Training batch size (default: 256)"
            echo "  --lr LEARNING_RATE        Learning rate (default: 5e-6)"
            echo "  --epochs N                Number of training epochs (default: 20)"
            echo "  --gpus N                  Number of GPUs per node (default: 8)"
            echo "  --exp-name NAME           Experiment name"
            exit 1
            ;;
    esac
done

# Set environment variables
export PYTHONPATH="${PYTHONPATH}:$(pwd)"
export TOKENIZERS_PARALLELISM=true
export NCCL_DEBUG=WARN
export VLLM_LOGGING_LEVEL=WARN

# Print configuration
echo "==========================================="
echo "Operator Selection Meta-Learning Training"
echo "==========================================="
echo "Config: $CONFIG_NAME"
echo "Overrides: $OVERRIDES"
echo "==========================================="
echo ""

# Run training
python -m promptr1_agent.src.main_agent \
    --config-name $CONFIG_NAME \
    $OVERRIDES

echo ""
echo "Training completed!"

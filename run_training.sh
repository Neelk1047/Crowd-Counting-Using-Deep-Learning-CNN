#!/bin/bash
# run_training.sh

echo "Starting CSRNet Training..."

# Debug mode (quick test)
echo "Running debug mode..."
python train_production.py --debug

# Full training
# echo "Running full training..."
# python train_production.py --config config.yaml --epochs 50 --batch-size 8 --lr 1e-4

# With GPU
# echo "Running with GPU..."
# python train_production.py --config config.yaml --device cuda --epochs 100
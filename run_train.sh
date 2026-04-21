#!/bin/bash
cd /home/chenj/multi-agent-rl-from-scratch
source ~/workspace/MARTI/.venv/bin/activate
python run_full_pipeline.py > outputs/training.log 2>&1
echo "Training completed"
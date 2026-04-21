#!/bin/bash
cd /home/chenj/multi-agent-rl-from-scratch
source ~/workspace/MARTI/.venv/bin/activate
python run_simple_train.py 2>&1 | tee outputs/training.log
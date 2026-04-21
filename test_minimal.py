#!/usr/bin/env python3
"""Minimal test - single step training"""
import sys
sys.path.insert(0, '/home/chenj/multi-agent-rl-from-scratch')

import torch
from src.models.qwen_agent import QwenAgent
from src.envs.math_debate import SingleAgentEnv

print("1. Loading model...")
agent = QwenAgent(
    model_path='/home/chenj/models/Qwen2.5-0.5B',
    lora_config={"r": 8}
)
print("2. Model loaded")

print("3. Creating env...")
env = SingleAgentEnv('/home/chenj/workspace/MARTI/data/MATH/train.json', max_samples=5)
obs = env.reset()
print("4. Env ready")

print("5. Testing generation...")
prompt = f"请解决以下数学问题。给出你的解答步骤和最终答案。\n\n问题: {obs['problem']}\n\n解答："
response = agent.generate(prompt, max_new_tokens=64)
print(f"6. Generated: {response[:100]}...")

print("\n✅ All tests passed!")
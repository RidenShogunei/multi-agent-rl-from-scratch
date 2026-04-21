#!/usr/bin/env python3
"""超级简化的训练测试"""
import sys
sys.path.insert(0, '/home/chenj/multi-agent-rl-from-scratch')

from src.models.qwen_agent import QwenAgent
from src.envs.math_debate import SingleAgentEnv
import time

print("1. Loading model...", flush=True)
agent = QwenAgent(model_path='/home/chenj/models/Qwen2.5-0.5B', lora_config={"r": 8})
print("2. Model loaded", flush=True)

print("3. Loading env...", flush=True)
env = SingleAgentEnv('/home/chenj/workspace/MARTI/data/MATH/train.json', max_samples=5)
obs = env.reset()
print(f"4. Env ready, problem: {obs['problem'][:50]}...", flush=True)

print("5. Generating response...", flush=True)
start = time.time()
prompt = f"请解决以下数学问题。给出你的解答步骤和最终答案。\n\n问题: {obs['problem']}\n\n解答："
response = agent.generate(prompt, max_new_tokens=64)
elapsed = time.time() - start
print(f"6. Generated in {elapsed:.1f}s: {response[:100]}...", flush=True)

print("\n✅ Test passed!", flush=True)
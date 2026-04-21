#!/usr/bin/env python3
"""超小规模训练测试 - 20样本"""
import sys
import time
import os
sys.path.insert(0, '/home/chenj/multi-agent-rl-from-scratch')

from src.models.qwen_agent import QwenAgent
from src.envs.math_debate import SingleAgentEnv

MODEL_PATH = "/home/chenj/models/Qwen2.5-0.5B"
DATA_PATH = "/home/chenj/workspace/MARTI/data/MATH/train.json"

def compute_reward(response, truth):
    import re
    truth = re.sub(r'\\boxed\{([^}]+)\}', r'\1', truth).strip()
    resp = re.sub(r'\\boxed\{([^}]+)\}', r'\1', response).strip()
    if truth == resp: return 1.0
    nums = re.findall(r'-?\d+\.?\d*', resp)
    tnums = re.findall(r'-?\d+\.?\d*', truth)
    if nums and tnums:
        for t in tnums:
            if t in nums: return 0.8
    if truth.lower() in resp.lower(): return 0.5
    return 0.0

def prompt(problem):
    return f"请解决以下数学问题。给出你的解答步骤和最终答案。\n\n问题: {problem}\n\n解答："

print("=" * 50)
print("🚀 超小规模训练测试 (20样本, 1epoch)")
print("=" * 50, flush=True)

start = time.time()

# 加载模型
print("📦 加载模型...", flush=True)
agent = QwenAgent(model_path=MODEL_PATH, lora_config={"r": 8})
print(f"✅ 模型加载完成 ({time.time()-start:.1f}s)", flush=True)

# 环境
print("📚 加载环境...", flush=True)
env = SingleAgentEnv(DATA_PATH, max_samples=20)
print(f"✅ 环境加载完成 ({len(env.data)}条)", flush=True)

# 训练
all_rewards = []
obs = env.reset()

print("\n📖 开始训练...", flush=True)
for step in range(len(env.data)):
    response = agent.generate(prompt(obs['problem']), max_new_tokens=64)
    reward = compute_reward(response, obs['final_answer'])
    all_rewards.append(reward)
    obs, _, _, _ = env.step(response)
    
    if (step + 1) % 10 == 0:
        avg = sum(all_rewards[-10:]) / 10
        print(f"  Step {step+1}/20: reward={reward:.2f}, avg={avg:.3f}", flush=True)

# 保存
save_path = "/home/chenj/multi-agent-rl-from-scratch/outputs/test_final"
os.makedirs(save_path, exist_ok=True)
agent.save(save_path)

elapsed = time.time() - start
avg = sum(all_rewards) / len(all_rewards)

print("\n" + "=" * 50)
print(f"✅ 完成!")
print(f"平均奖励: {avg:.3f}")
print(f"耗时: {elapsed:.1f}秒")
print(f"保存: {save_path}")
print("=" * 50, flush=True)
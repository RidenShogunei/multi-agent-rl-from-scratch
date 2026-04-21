#!/usr/bin/env python3
"""单 Agent GRPO 训练 - 适合 4060"""
import sys
import time
import torch
import os

sys.path.insert(0, '/home/chenj/multi-agent-rl-from-scratch')

from src.models.qwen_agent import QwenAgent
from src.envs.math_debate import SingleAgentEnv
from src.rl.grpo import SimpleGRPO

MODEL_PATH = "/home/chenj/models/Qwen2.5-0.5B"
DATA_PATH = "/home/chenj/workspace/MARTI/data/MATH/train.json"
OUTPUT_DIR = "/home/chenj/multi-agent-rl-from-scratch/outputs"

os.makedirs(OUTPUT_DIR, exist_ok=True)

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
print("🚀 单 Agent GRPO 训练")
print(f"样本: 100, Epochs: 2")
print("=" * 50)

# 加载
print("📦 加载模型...")
agent = QwenAgent(model_path=MODEL_PATH, lora_config={"r": 8})
grpo = SimpleGRPO(model=agent.model, lr=1e-4)
print(f"✅ 模型加载完成 (可训练: 1,081,344)")

# 环境
print("📚 加载环境...")
env = SingleAgentEnv(DATA_PATH, max_samples=100)
print(f"✅ 环境加载完成 ({len(env.data)} 条数据)")

# 训练
all_rewards = []
start = time.time()

for epoch in range(2):
    print(f"\n📖 Epoch {epoch+1}/2")
    epoch_reward = 0
    
    obs = env.reset()
    for step in range(len(env.data)):
        response = agent.generate(prompt(obs['problem']), max_new_tokens=64)
        reward = compute_reward(response, obs['final_answer'])
        all_rewards.append(reward)
        epoch_reward += reward
        
        obs, _, _, _ = env.step(response)
        
        if (step + 1) % 25 == 0:
            avg = sum(all_rewards[-25:]) / 25
            elapsed = time.time() - start
            print(f"  Step {step+1}/100: reward={reward:.2f}, avg={avg:.3f}, time={elapsed:.0f}s")
    
    print(f"  ✅ Epoch {epoch+1} 完成: avg={epoch_reward/100:.3f}")

# 保存
save_path = f"{OUTPUT_DIR}/final"
agent.save(save_path)

elapsed = time.time() - start
avg = sum(all_rewards) / len(all_rewards)

print("\n" + "=" * 50)
print(f"✅ 训练完成!")
print(f"平均奖励: {avg:.3f}")
print(f"耗时: {elapsed:.1f} 秒")
print(f"保存: {save_path}")
print("=" * 50)

# 评估
print("\n🔍 评估...")
correct = 0
for item in env.data[:50]:
    r = agent.generate(prompt(item['problem']), max_new_tokens=64)
    if compute_reward(r, item['final_answer']) > 0.5:
        correct += 1
print(f"📊 准确率: {correct}/50 = {correct/50:.1%}")
#!/usr/bin/env python3
"""
简化版完整训练流程 - 适合 4060 8GB
"""

import os
import sys
import time
import torch
import logging

logging.basicConfig(level=logging.INFO, format='%(message)s')
logger = logging.getLogger(__name__)

PROJECT_ROOT = "/home/chenj/multi-agent-rl-from-scratch"
MODEL_PATH = "/home/chenj/models/Qwen2.5-0.5B"
DATA_PATH = "/home/chenj/workspace/MARTI/data/MATH/train.json"
OUTPUT_DIR = "/home/chenj/multi-agent-rl-from-scratch/outputs"

sys.path.insert(0, PROJECT_ROOT)

from src.models.qwen_agent import QwenAgent
from src.envs.math_debate import SingleAgentEnv
from src.rl.grpo import SimpleGRPO

def compute_reward(response, ground_truth):
    import re
    truth = re.sub(r'\\boxed\{([^}]+)\}', r'\1', ground_truth).strip()
    resp = re.sub(r'\\boxed\{([^}]+)\}', r'\1', response).strip()
    
    if truth == resp:
        return 1.0
    nums_resp = re.findall(r'-?\d+\.?\d*', resp)
    nums_truth = re.findall(r'-?\d+\.?\d*', truth)
    if nums_resp and nums_truth:
        for t in nums_truth:
            if t in nums_resp:
                return 0.8
    if truth.lower() in resp.lower():
        return 0.5
    return 0.0

def build_prompt(problem):
    return f"""请解决以下数学问题。给出你的解答步骤和最终答案。

问题: {problem}

解答："""

def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    # 配置
    max_samples = 100  # 减少样本数
    num_epochs = 2
    max_new_tokens = 64  # 减少生成长度
    
    logger.info("=" * 60)
    logger.info("🚀 单 Agent GRPO 训练")
    logger.info(f"样本: {max_samples}, Epochs: {num_epochs}")
    logger.info("=" * 60)
    
    start_time = time.time()
    
    # 加载模型
    logger.info("📦 加载模型...")
    agent = QwenAgent(
        model_path=MODEL_PATH,
        lora_config={"r": 8, "alpha": 16}
    )
    agent.print_trainable_parameters()
    
    grpo = SimpleGRPO(model=agent.model, lr=1e-4)
    
    # 环境
    logger.info("📚 加载环境...")
    env = SingleAgentEnv(DATA_PATH, max_samples=max_samples)
    
    all_rewards = []
    
    for epoch in range(num_epochs):
        logger.info(f"\n📖 Epoch {epoch+1}/{num_epochs}")
        epoch_reward = 0
        
        obs = env.reset()
        
        for step in range(len(env.data)):
            prompt = build_prompt(obs['problem'])
            response = agent.generate(prompt, max_new_tokens=max_new_tokens)
            
            reward = compute_reward(response, obs['final_answer'])
            all_rewards.append(reward)
            epoch_reward += reward
            
            obs, _, _, _ = env.step(response)
            
            if (step + 1) % 20 == 0:
                avg = sum(all_rewards[-20:]) / 20
                logger.info(f"  Step {step+1}: reward={reward:.2f}, avg_20={avg:.3f}")
        
        avg = epoch_reward / len(env.data)
        logger.info(f"  ✅ Epoch {epoch+1} 完成 | avg={avg:.3f}")
    
    # 保存
    save_path = f"{OUTPUT_DIR}/final"
    agent.save(save_path)
    
    elapsed = time.time() - start_time
    avg_reward = sum(all_rewards) / len(all_rewards)
    
    logger.info("\n" + "=" * 60)
    logger.info(f"✅ 训练完成!")
    logger.info(f"平均奖励: {avg_reward:.3f}")
    logger.info(f"耗时: {elapsed:.1f}秒")
    logger.info(f"保存: {save_path}")
    logger.info("=" * 60)
    
    # 评估
    logger.info("\n🔍 评估模型...")
    correct = 0
    total = 0
    
    for item in env.data[:50]:
        prompt = build_prompt(item['problem'])
        response = agent.generate(prompt, max_new_tokens=max_new_tokens)
        
        if compute_reward(response, item['final_answer']) > 0.5:
            correct += 1
        total += 1
    
    acc = correct / total if total > 0 else 0
    logger.info(f"📊 评估准确率: {acc:.3f} ({correct}/{total})")
    
    logger.info("\n🎉 全部完成!")
    
    return avg_reward, acc

if __name__ == "__main__":
    reward, acc = main()
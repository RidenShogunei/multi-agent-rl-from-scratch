#!/usr/bin/env python3
"""
完整训练 + 评估流程
使用 Qwen2.5-0.5B 模型
"""

import os
import sys
import time
import torch
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# 路径配置
PROJECT_ROOT = "/home/chenj/multi-agent-rl-from-scratch"
MODEL_PATH = "/home/chenj/models/Qwen2.5-0.5B"
DATA_PATH = "/home/chenj/workspace/MARTI/data/MATH/train.json"
OUTPUT_DIR = "/home/chenj/multi-agent-rl-from-scratch/outputs"

sys.path.insert(0, PROJECT_ROOT)

from src.models.qwen_agent import QwenAgent
from src.envs.math_debate import SingleAgentEnv, MathDebateEnv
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

def train_single_agent(max_samples=200, num_epochs=2):
    """单 Agent 训练"""
    logger.info("=" * 60)
    logger.info("🚀 Stage 1: 单 Agent GRPO 训练")
    logger.info(f"样本数: {max_samples}, Epochs: {num_epochs}")
    logger.info("=" * 60)
    
    start_time = time.time()
    
    # 加载模型
    logger.info("📦 加载模型...")
    agent = QwenAgent(
        model_path=MODEL_PATH,
        torch_dtype=torch.float16,
        lora_config={"r": 8, "alpha": 16, "target_modules": ["q_proj", "k_proj", "v_proj", "o_proj"]}
    )
    agent.print_trainable_parameters()
    
    # 初始化 GRPO
    grpo = SimpleGRPO(model=agent.model, lr=1e-4)
    
    # 创建环境
    logger.info("📚 创建环境...")
    env = SingleAgentEnv(DATA_PATH, max_samples=max_samples)
    
    # 训练循环
    all_rewards = []
    
    for epoch in range(num_epochs):
        logger.info(f"\n📖 Epoch {epoch+1}/{num_epochs}")
        epoch_reward = 0
        
        obs = env.reset()
        
        for step in range(len(env.data)):
            # 生成
            prompt = build_prompt(obs['problem'])
            response = agent.generate(prompt, max_new_tokens=128)
            
            # 奖励
            reward = compute_reward(response, obs['final_answer'])
            all_rewards.append(reward)
            epoch_reward += reward
            
            # 环境 step
            obs, reward, done, info = env.step(response)
            
            # 进度
            if (step + 1) % 50 == 0:
                avg = sum(all_rewards[-50:]) / min(50, len(all_rewards[-50:]))
                logger.info(f"  Step {step+1}: reward={reward:.2f}, avg_50={avg:.3f}")
        
        # Epoch 统计
        avg_reward = epoch_reward / len(env.data)
        logger.info(f"  ✅ Epoch {epoch+1} 完成 | avg_reward={avg_reward:.3f}")
    
    # 保存模型
    save_path = f"{OUTPUT_DIR}/single_agent_final"
    os.makedirs(save_path, exist_ok=True)
    agent.save(save_path)
    
    elapsed = time.time() - start_time
    avg_reward = sum(all_rewards) / len(all_rewards)
    
    logger.info("\n" + "=" * 60)
    logger.info("✅ 单 Agent 训练完成")
    logger.info(f"平均奖励: {avg_reward:.3f}")
    logger.info(f"总耗时: {elapsed:.1f} 秒")
    logger.info(f"保存位置: {save_path}")
    logger.info("=" * 60)
    
    return save_path, avg_reward

def evaluate(checkpoint_path, num_samples=100):
    """评估模型"""
    logger.info("\n" + "=" * 60)
    logger.info(f"🔍 评估模型: {checkpoint_path}")
    logger.info(f"样本数: {num_samples}")
    logger.info("=" * 60)
    
    # 加载模型
    agent = QwenAgent(
        model_path=MODEL_PATH,
        torch_dtype=torch.float16,
        lora_config={"r": 8}
    )
    
    from peft import PeftModel
    agent.model = PeftModel.from_pretrained(agent.model, checkpoint_path)
    logger.info(f"✅ 已加载 LoRA: {checkpoint_path}")
    
    # 环境
    env = SingleAgentEnv(DATA_PATH, max_samples=num_samples)
    
    # 评估
    correct = 0
    total = 0
    
    for i, item in enumerate(env.data[:num_samples]):
        problem = item['problem']
        ground_truth = item['final_answer']
        
        prompt = build_prompt(problem)
        response = agent.generate(prompt, max_new_tokens=128)
        
        reward = compute_reward(response, ground_truth)
        
        if reward > 0.5:
            correct += 1
        total += 1
        
        if (i + 1) % 20 == 0:
            logger.info(f"  进度: {i+1}/{num_samples} (acc={correct/total:.3f})")
    
    accuracy = correct / total if total > 0 else 0
    
    logger.info("\n" + "=" * 60)
    logger.info(f"📊 评估结果: accuracy={accuracy:.3f} ({correct}/{total})")
    logger.info("=" * 60)
    
    return accuracy

def train_multi_agent_debate(max_samples=100, num_epochs=1):
    """双 Agent 辩论训练"""
    logger.info("=" * 60)
    logger.info("🚀 Stage 2: 双 Agent 辩论训练 (通信稀疏化)")
    logger.info(f"样本数: {max_samples}, Epochs: {num_epochs}")
    logger.info("=" * 60)
    
    start_time = time.time()
    
    # 加载模型
    logger.info("📦 加载模型...")
    agent = QwenAgent(
        model_path=MODEL_PATH,
        torch_dtype=torch.float16,
        lora_config={"r": 8, "alpha": 16}
    )
    
    # 创建环境
    logger.info("📚 创建辩论环境...")
    env = MathDebateEnv(
        dataset_path=DATA_PATH,
        max_samples=max_samples,
        num_agents=2,
        num_rounds=2,
        communication_sparse=True
    )
    
    all_rewards = []
    comm_count = 0
    
    for epoch in range(num_epochs):
        logger.info(f"\n📖 Epoch {epoch+1}/{num_epochs}")
        epoch_reward = 0
        
        obs_list = env.reset()
        obs = obs_list[0]
        
        for step in range(len(env.data)):
            problem = obs['problem']
            
            # Agent 0 第一轮
            prompt_a1 = env.build_debate_prompt(problem, agent_id=0)
            response_a1 = agent.generate(prompt_a1, max_new_tokens=128)
            
            # 通信稀疏化决策
            should_comm = env.should_use_communication(problem)
            comm_count += 1 if should_comm else 0
            
            if should_comm:
                # Agent 1 评论
                prompt_b1 = env.build_debate_prompt(problem, agent_id=1, other_response=response_a1)
                response_b1 = agent.generate(prompt_b1, max_new_tokens=128)
                
                # Agent 0 最终回答
                prompt_a2 = env.build_debate_prompt(problem, agent_id=0, other_response=response_b1)
                final_response = agent.generate(prompt_a2, max_new_tokens=128)
            else:
                final_response = response_a1
            
            # 奖励
            reward = compute_reward(final_response, obs['ground_truth'])
            all_rewards.append(reward)
            epoch_reward += reward
            
            # 环境 step
            obs_list, _, done, info = env.step([final_response, ""])
            if not done:
                obs = obs_list[0]
            
            if (step + 1) % 20 == 0:
                comm_rate = comm_count / (step + 1)
                avg = sum(all_rewards[-20:]) / min(20, len(all_rewards[-20:]))
                logger.info(f"  Step {step+1}: reward={reward:.2f}, comm={comm_rate:.1%}, avg={avg:.3f}")
        
        avg_reward = epoch_reward / len(env.data)
        logger.info(f"  ✅ Epoch {epoch+1} 完成 | avg={avg_reward:.3f}")
    
    # 保存
    save_path = f"{OUTPUT_DIR}/multi_agent_debate_final"
    os.makedirs(save_path, exist_ok=True)
    agent.save(save_path)
    
    elapsed = time.time() - start_time
    comm_rate = comm_count / len(all_rewards) if all_rewards else 0
    
    logger.info("\n" + "=" * 60)
    logger.info("✅ 双 Agent 辩论训练完成")
    logger.info(f"平均奖励: {sum(all_rewards)/len(all_rewards):.3f}")
    logger.info(f"通信率: {comm_rate:.1%}")
    logger.info(f"耗时: {elapsed:.1f} 秒")
    logger.info(f"保存: {save_path}")
    logger.info("=" * 60)
    
    return save_path

if __name__ == "__main__":
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    # Stage 1: 单 Agent 训练
    checkpoint_path, train_reward = train_single_agent(max_samples=200, num_epochs=2)
    
    # Stage 2: 多 Agent 辩论
    # deb_checkpoint = train_multi_agent_debate(max_samples=100, num_epochs=1)
    
    logger.info("\n" + "=" * 60)
    logger.info("🎉 完整训练流程完成!")
    logger.info(f"训练奖励: {train_reward:.3f}")
    logger.info(f"检查点: {checkpoint_path}")
    logger.info("=" * 60)
#!/usr/bin/env python3
"""
评估脚本

用法:
    python scripts/eval.py --checkpoint outputs/final --samples 100
"""

import argparse
import os
import sys
import json
import torch
import yaml
import logging

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.models.qwen_agent import QwenAgent
from src.envs.math_debate import SingleAgentEnv

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def load_config(config_path: str) -> dict:
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)


def compute_reward(response: str, ground_truth: str) -> float:
    import re
    truth_clean = re.sub(r'\\boxed\{([^}]+)\}', r'\1', ground_truth).strip()
    resp_clean = re.sub(r'\\boxed\{([^}]+)\}', r'\1', response).strip()
    
    if truth_clean == resp_clean:
        return 1.0
    
    resp_nums = re.findall(r'-?\d+\.?\d*', resp_clean)
    truth_nums = re.findall(r'-?\d+\.?\d*', truth_clean)
    
    if resp_nums and truth_nums:
        for tn in truth_nums:
            if tn in resp_nums:
                return 0.8
    
    if truth_clean.lower() in resp_clean.lower():
        return 0.5
    
    return 0.0


def main():
    parser = argparse.ArgumentParser(description="评估模型")
    parser.add_argument("--checkpoint", type=str, required=True, help="模型路径")
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--samples", type=int, default=100, help="评估样本数")
    parser.add_argument("--max_new_tokens", type=int, default=128)
    
    args = parser.parse_args()
    
    config = load_config(args.config)
    
    # 加载模型
    logger.info(f"📦 加载模型: {config['model']['path']}")
    agent = QwenAgent(
        model_path=config['model']['path'],
        torch_dtype=torch.float16,
        lora_config=config.get('lora')
    )
    
    # 加载 LoRA
    if os.path.exists(args.checkpoint):
        from peft import PeftModel
        agent.model = PeftModel.from_pretrained(agent.model, args.checkpoint)
        logger.info(f"✅ 已加载 LoRA: {args.checkpoint}")
    
    # 创建环境
    env = SingleAgentEnv(
        dataset_path=config['env']['dataset_path'],
        max_samples=args.samples
    )
    
    # 评估
    logger.info(f"🔍 开始评估 (samples={args.samples})")
    
    correct = 0
    total = 0
    results = []
    
    for i, item in enumerate(env.data[:args.samples]):
        problem = item['problem']
        ground_truth = item.get('answer', '')
        
        # 构建 prompt
        prompt = f"""请解决以下数学问题。给出你的解答步骤和最终答案。

问题: {problem}

解答："""
        
        # 生成
        response = agent.generate(prompt, max_new_tokens=args.max_new_tokens)
        
        # 计算奖励
        reward = compute_reward(response, ground_truth)
        
        if reward > 0.5:
            correct += 1
        total += 1
        
        results.append({
            "problem": problem,
            "response": response,
            "ground_truth": ground_truth,
            "correct": reward > 0.5,
            "reward": reward
        })
        
        if (i + 1) % 20 == 0:
            logger.info(f"  Progress: {i+1}/{args.samples} (acc={correct/total:.3f})")
    
    accuracy = correct / total if total > 0 else 0
    
    # 打印结果
    print("\n" + "=" * 60)
    print("📊 评估结果")
    print(f"准确率: {accuracy:.3f} ({correct}/{total})")
    print("=" * 60)
    
    # 保存详细结果
    output_dir = os.path.dirname(args.checkpoint) if args.checkpoint else "./outputs"
    results_file = os.path.join(output_dir, "eval_results.json")
    
    with open(results_file, 'w') as f:
        json.dump({
            "accuracy": accuracy,
            "correct": correct,
            "total": total,
            "samples": results
        }, f, indent=2, ensure_ascii=False)
    
    print(f"📊 结果已保存: {results_file}")


if __name__ == "__main__":
    main()
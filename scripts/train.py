#!/usr/bin/env python3
"""
训练脚本

用法:
    python scripts/train.py --config configs/default.yaml --stage single
    python scripts/train.py --config configs/default.yaml --stage multi
"""

import argparse
import os
import sys
import yaml
import logging

# 添加项目根目录到 path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.training.trainer import Trainer

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)


def load_config(config_path: str) -> dict:
    """加载配置文件"""
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    return config


def main():
    parser = argparse.ArgumentParser(description="训练多 Agent RL 模型")
    parser.add_argument(
        "--config",
        type=str,
        default="configs/default.yaml",
        help="配置文件路径"
    )
    parser.add_argument(
        "--stage",
        type=str,
        choices=["single", "multi"],
        default="single",
        help="训练阶段: single (单Agent) 或 multi (多Agent辩论)"
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default=None,
        help="输出目录 (覆盖配置文件)"
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default=None,
        help="从 checkpoint 恢复训练"
    )
    
    args = parser.parse_args()
    
    # 加载配置
    config = load_config(args.config)
    
    # 合并命令行参数
    if args.output_dir:
        config['output']['dir'] = args.output_dir
    
    output_dir = os.path.join(
        config['output']['dir'],
        config['output']['experiment_name'],
        args.stage
    )
    
    print("=" * 60)
    print("Training start")
    print(f"Stage: {args.stage}")
    print(f"Output: {output_dir}")
    print(f"Model: {config['model']['path']}")
    print(f"Samples: {config['training']['max_samples']}")
    print("=" * 60)
    
    # 初始化训练器
    trainer = Trainer(
        model_path=config['model']['path'],
        output_dir=output_dir,
        lora_config=config.get('lora'),
        quantization_config=config.get('quantization'),
        training_config=config.get('training', {})
    )
    
    # 设置环境
    env_config = config.get('env', {})
    dataset_path = env_config.get('dataset_path')
    
    if args.stage == "single":
        trainer.setup_env(dataset_path, env_type="single")
        results = trainer.train_single_agent()
    elif args.stage == "multi":
        trainer.setup_env(dataset_path, env_type="multi")
        results = trainer.train_multi_agent_debate()
    
    # 打印结果
    print("\n" + "=" * 60)
    print("Training done")
    print(f"平均奖励: {results.get('avg_reward', 0):.3f}")
    print(f"最佳奖励: {results.get('best_reward', 0):.3f}")
    print(f"总步数: {results.get('total_steps', 0)}")
    if 'comm_rate' in results:
        print(f"通信率: {results.get('comm_rate', 0):.1%}")
    print(f"输出目录: {output_dir}")
    print("=" * 60)
    
    # 保存结果
    import json
    results_path = os.path.join(output_dir, "results.json")
    with open(results_path, 'w') as f:
        json.dump(results, f, indent=2)
    print(f"Results saved: {results_path}")


if __name__ == "__main__":
    main()

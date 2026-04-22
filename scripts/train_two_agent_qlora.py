#!/usr/bin/env python3
"""
Train two independent QLoRA agents for math debate RL.
"""

import argparse
import json
import logging
import os
import sys

import yaml

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.training.two_agent_qlora_trainer import TwoAgentQLoRATrainer


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)


def load_config(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/two_agent_qlora_check.yaml")
    parser.add_argument("--output_dir", default=None)
    args = parser.parse_args()

    config = load_config(args.config)
    if args.output_dir:
        config["output"]["dir"] = args.output_dir

    output_dir = os.path.join(
        config["output"]["dir"],
        config["output"]["experiment_name"],
        "two_agent_qlora",
    )

    print("=" * 60)
    print("Two-agent QLoRA RL start")
    print(f"Output: {output_dir}")
    print(f"Model: {config['model']['path']}")
    print(f"Samples: {config['training']['max_samples']}")
    print("=" * 60)

    trainer = TwoAgentQLoRATrainer(
        model_path=config["model"]["path"],
        output_dir=output_dir,
        lora_config=config.get("lora"),
        quantization_config=config.get("quantization"),
        training_config=config.get("training", {}),
    )
    trainer.setup_env(config["env"]["dataset_path"])
    results = trainer.train()

    os.makedirs(output_dir, exist_ok=True)
    results_path = os.path.join(output_dir, "results.json")
    with open(results_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    print("=" * 60)
    print("Two-agent QLoRA RL done")
    print(f"Average reward: {results.get('avg_reward', 0):.3f}")
    print(f"Best reward: {results.get('best_reward', 0):.3f}")
    print(f"Total steps: {results.get('total_steps', 0)}")
    print(f"Results saved: {results_path}")
    print("=" * 60)


if __name__ == "__main__":
    main()

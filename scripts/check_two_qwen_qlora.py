#!/usr/bin/env python3
"""
Check whether two independent 4-bit Qwen0.5B + LoRA agents can train on this GPU.
"""

import argparse
import json
import os
import sys
from pathlib import Path

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.models.qwen_agent import QwenAgent
from src.rl.grpo import SimpleGRPO


def gpu_report(label: str):
    if not torch.cuda.is_available():
        print(f"{label}: cuda unavailable")
        return

    free, total = torch.cuda.mem_get_info()
    allocated = torch.cuda.memory_allocated()
    reserved = torch.cuda.memory_reserved()
    print(
        f"{label}: free={free / 1024**3:.2f}GB total={total / 1024**3:.2f}GB "
        f"allocated={allocated / 1024**3:.2f}GB reserved={reserved / 1024**3:.2f}GB"
    )


def compute_reward(response: str, truth: str) -> float:
    return 0.2 if response.strip() else 0.0


def build_tensors(agent: QwenAgent, prompt: str, response: str, max_seq_len: int):
    tokenizer = agent.tokenizer
    device = agent.model.device

    prompt_ids = tokenizer(prompt, return_tensors="pt", add_special_tokens=False)["input_ids"][0]
    response_ids = tokenizer(response, return_tensors="pt", add_special_tokens=False)["input_ids"][0]

    if response_ids.numel() == 0:
        fallback_id = tokenizer.eos_token_id or tokenizer.pad_token_id
        response_ids = torch.tensor([fallback_id], dtype=torch.long)

    input_ids = torch.cat([prompt_ids, response_ids], dim=0)
    prompt_len = prompt_ids.size(0)

    if input_ids.size(0) > max_seq_len:
        overflow = input_ids.size(0) - max_seq_len
        input_ids = input_ids[-max_seq_len:]
        prompt_len = max(0, prompt_len - overflow)

    attention_mask = torch.ones_like(input_ids)
    response_mask = torch.zeros_like(input_ids)
    response_mask[prompt_len:] = 1
    if response_mask.sum() == 0:
        response_mask[-1] = 1

    return (
        input_ids.unsqueeze(0).to(device),
        attention_mask.unsqueeze(0).to(device),
        response_mask.unsqueeze(0).to(device),
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", default="/home/chenj/models/Qwen2.5-0.5B")
    parser.add_argument("--dataset_path", default="/home/chenj/workspace/MARTI/data/MATH/train.json")
    parser.add_argument("--max_new_tokens", type=int, default=8)
    parser.add_argument("--max_seq_len", type=int, default=128)
    args = parser.parse_args()

    print("torch:", torch.__version__)
    print("cuda:", torch.cuda.is_available())
    if torch.cuda.is_available():
        print("gpu:", torch.cuda.get_device_name(0))
    gpu_report("start")

    quantization_config = {
        "load_in_4bit": True,
        "bnb_4bit_quant_type": "nf4",
        "bnb_4bit_compute_dtype": "float16",
        "bnb_4bit_use_double_quant": True,
    }
    lora_config = {
        "r": 8,
        "alpha": 16,
        "dropout": 0.05,
        "target_modules": ["q_proj", "k_proj", "v_proj", "o_proj"],
    }

    print("loading agent0")
    agent0 = QwenAgent(
        model_path=args.model_path,
        torch_dtype=torch.float16,
        lora_config=lora_config,
        quantization_config=quantization_config,
    )
    grpo0 = SimpleGRPO(agent0.model, lr=1e-4, entropy_coeff=0.005, grad_accum_steps=1)
    gpu_report("after agent0")

    print("loading agent1")
    agent1 = QwenAgent(
        model_path=args.model_path,
        torch_dtype=torch.float16,
        lora_config=lora_config,
        quantization_config=quantization_config,
    )
    grpo1 = SimpleGRPO(agent1.model, lr=1e-4, entropy_coeff=0.005, grad_accum_steps=1)
    gpu_report("after agent1")

    data = json.loads(Path(args.dataset_path).read_text(encoding="utf-8"))
    item = data[0]
    problem = item.get("problem", item.get("prompt", "Compute 2+2."))
    truth = item.get("answer", "")
    prompt = f"Please solve this math problem and give the final answer.\n\nProblem: {problem}\n\nSolution:"

    print("generating agent0")
    response0 = agent0.generate(prompt, max_new_tokens=args.max_new_tokens)
    reward0 = compute_reward(response0, truth)
    tensors0 = build_tensors(agent0, prompt, response0, args.max_seq_len)
    update0 = grpo0.update(*tensors0, rewards=torch.tensor([reward0], dtype=torch.float32, device=tensors0[0].device))
    gpu_report("after agent0 update")

    print("generating agent1")
    critique_prompt = f"{prompt}\n\nAgent 0 answer: {response0}\n\nCritique and improve:"
    response1 = agent1.generate(critique_prompt, max_new_tokens=args.max_new_tokens)
    reward1 = compute_reward(response1, truth)
    tensors1 = build_tensors(agent1, critique_prompt, response1, args.max_seq_len)
    update1 = grpo1.update(*tensors1, rewards=torch.tensor([reward1], dtype=torch.float32, device=tensors1[0].device))
    gpu_report("after agent1 update")

    print("OK two independent QLoRA agents ran")
    print("agent0_loss:", update0["total_loss"])
    print("agent1_loss:", update1["total_loss"])


if __name__ == "__main__":
    main()

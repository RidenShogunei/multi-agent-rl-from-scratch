#!/usr/bin/env python3
"""
Benchmark two independent QLoRA agents on local math datasets.
"""

import argparse
import json
import os
import random
import re
import sys
from pathlib import Path
from typing import Dict, List

import torch
import yaml
from peft import PeftModel
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.models.qwen_agent import QwenAgent


def load_config(path: str) -> Dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_dataset(path: str, limit: int = 0) -> List[Dict]:
    if path == "gsm8k":
        path = "/home/chenj/experiment/data/gsm8k/test"
    elif path == "math":
        path = "/home/chenj/workspace/MARTI/data/MATH/test.json"
    elif path == "amc":
        path = "/home/chenj/workspace/MARTI/data/AMC/test.jsonl"
    elif path == "aime":
        path = "/home/chenj/workspace/MARTI/data/AIME/test.jsonl"

    dataset_path = Path(path)
    if dataset_path.is_dir():
        from datasets import load_from_disk

        rows = list(load_from_disk(str(dataset_path)))
        return rows[:limit] if limit else rows

    if dataset_path.suffix == ".jsonl":
        rows = [json.loads(line) for line in dataset_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    else:
        rows = json.loads(dataset_path.read_text(encoding="utf-8"))
    return rows[:limit] if limit else rows


def normalize_item(item: Dict) -> Dict:
    problem = item.get("problem", item.get("prompt", item.get("question", "")))
    answer = item.get("answer", item.get("extracted_groundtruth", ""))
    if not answer:
        answer = item.get("final_answer", "")
    if "####" in str(answer):
        answer = str(answer).split("####")[-1].strip()
    return {"problem": problem, "answer": str(answer), "raw": item}


def clean_answer(text: str) -> str:
    text = re.sub(r"\\boxed\{([^}]+)\}", r"\1", str(text))
    text = re.sub(r"\$([^$]+)\$", r"\1", text)
    text = text.strip()
    text = re.sub(r"\s+", " ", text)
    text = text.rstrip(".。")
    return text


def extract_final_answer(text: str) -> str:
    text = str(text).strip()
    if not text:
        return ""

    markers = [
        r"####\s*(.+)$",
        r"(?:final answer|answer is|therefore,? the answer is)\s*[:：]?\s*(.+)$",
        r"(?:答案|最终答案)\s*[:：]?\s*(.+)$",
    ]
    for pattern in markers:
        matches = re.findall(pattern, text, flags=re.IGNORECASE | re.MULTILINE)
        if matches:
            return clean_answer(matches[-1].splitlines()[0])

    boxed = re.findall(r"\\boxed\{([^}]+)\}", text)
    if boxed:
        return clean_answer(boxed[-1])

    # GSM8K-style evaluation usually takes the final numeric answer.
    numbers = re.findall(r"-?\d+(?:,\d{3})*(?:\.\d+)?", text)
    if numbers:
        return numbers[-1].replace(",", "")

    return clean_answer(text.splitlines()[-1])


def numerically_equal(left: str, right: str) -> bool:
    try:
        return abs(float(left.replace(",", "")) - float(right.replace(",", ""))) < 1e-6
    except ValueError:
        return False


def score_response(response: str, ground_truth: str) -> float:
    truth_clean = extract_final_answer(ground_truth)
    resp_clean = extract_final_answer(response)

    if truth_clean and truth_clean == resp_clean:
        return 1.0

    if truth_clean and resp_clean and numerically_equal(truth_clean, resp_clean):
        return 1.0

    if truth_clean and resp_clean and truth_clean.lower() == resp_clean.lower():
        return 1.0

    return 0.0


def solver_prompt(problem: str) -> str:
    return (
        "You are Agent 0, a math solver. Solve the problem step by step "
        "and end with the final answer.\n\n"
        f"Problem: {problem}\n\n"
        "Solution:"
    )


def critic_prompt(problem: str, solver_answer: str) -> str:
    return (
        "You are Agent 1, a math critic. Review Agent 0's answer. "
        "Point out mistakes and provide a corrected solution if needed.\n\n"
        f"Problem: {problem}\n\n"
        f"Agent 0 answer:\n{solver_answer}\n\n"
        "Critique:"
    )


def revision_prompt(problem: str, solver_answer: str, critique: str) -> str:
    return (
        "You are Agent 0. Revise your answer using Agent 1's critique. "
        "End with the final answer.\n\n"
        f"Problem: {problem}\n\n"
        f"Original answer:\n{solver_answer}\n\n"
        f"Agent 1 critique:\n{critique}\n\n"
        "Revised solution:"
    )


def load_agent(model_path: str, adapter_path: str, quantization_config: Dict) -> QwenAgent:
    agent = QwenAgent(
        model_path=model_path,
        torch_dtype=torch.float16,
        lora_config=None,
        quantization_config=quantization_config,
    )
    agent.model = PeftModel.from_pretrained(agent.model, adapter_path)
    agent.model.eval()
    return agent


def load_base_agent(model_path: str, quantization_config: Dict) -> QwenAgent:
    agent = QwenAgent(
        model_path=model_path,
        torch_dtype=torch.float16,
        lora_config=None,
        quantization_config=quantization_config,
    )
    agent.model.eval()
    return agent


def evaluate_base(agent: QwenAgent, rows: List[Dict], max_new_tokens: int, label: str = "base") -> Dict:
    results = []
    correct = 0
    total_reward = 0.0

    for idx, item in enumerate(tqdm(rows, desc=label)):
        problem = item["problem"]
        answer = item["answer"]
        p0 = solver_prompt(problem)
        final = agent.generate(p0, max_new_tokens=max_new_tokens, do_sample=False)
        reward = score_response(final, answer)
        predicted_answer = extract_final_answer(final)
        expected_answer = extract_final_answer(answer)
        is_correct = reward > 0.5
        correct += int(is_correct)
        total_reward += reward
        results.append(
            {
                "index": idx,
                "problem": problem,
                "ground_truth": answer,
                "expected_answer": expected_answer,
                "final": final,
                "predicted_answer": predicted_answer,
                "reward": reward,
                "correct": is_correct,
            }
        )

    total = len(results)
    return {
        "accuracy": correct / total if total else 0.0,
        "avg_reward": total_reward / total if total else 0.0,
        "correct": correct,
        "samples": total,
        "results": results,
    }


def evaluate_agent0(agent0: QwenAgent, rows: List[Dict], max_new_tokens: int) -> Dict:
    return evaluate_base(agent0, rows, max_new_tokens, label="agent0")


def evaluate_two_agent(agent0: QwenAgent, agent1: QwenAgent, rows: List[Dict], max_new_tokens: int) -> Dict:
    results = []
    correct = 0
    total_reward = 0.0

    for idx, item in enumerate(tqdm(rows, desc="two_agent")):
        problem = item["problem"]
        answer = item["answer"]

        p0 = solver_prompt(problem)
        initial = agent0.generate(p0, max_new_tokens=max_new_tokens, do_sample=False)

        p1 = critic_prompt(problem, initial)
        critique = agent1.generate(p1, max_new_tokens=max_new_tokens, do_sample=False)

        p2 = revision_prompt(problem, initial, critique)
        final = agent0.generate(p2, max_new_tokens=max_new_tokens, do_sample=False)

        reward = score_response(final, answer)
        predicted_answer = extract_final_answer(final)
        expected_answer = extract_final_answer(answer)
        is_correct = reward > 0.5
        correct += int(is_correct)
        total_reward += reward

        results.append(
            {
                "index": idx,
                "problem": problem,
                "ground_truth": answer,
                "expected_answer": expected_answer,
                "initial": initial,
                "critique": critique,
                "final": final,
                "predicted_answer": predicted_answer,
                "reward": reward,
                "correct": is_correct,
            }
        )

    total = len(results)
    return {
        "accuracy": correct / total if total else 0.0,
        "avg_reward": total_reward / total if total else 0.0,
        "correct": correct,
        "samples": total,
        "results": results,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/two_agent_qlora_8gb_50.yaml")
    parser.add_argument(
        "--checkpoint",
        default="outputs/two_agent_qlora_8gb_50/two_agent_qlora/checkpoint_final",
    )
    parser.add_argument("--benchmark", default="/home/chenj/workspace/MARTI/data/MATH/test.json")
    parser.add_argument("--mode", choices=["base", "agent0", "two_agent", "all"], default="two_agent")
    parser.add_argument("--samples", type=int, default=20)
    parser.add_argument("--max_new_tokens", type=int, default=32)
    parser.add_argument("--single_budget_multiplier", type=int, default=3)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--shuffle", action="store_true")
    parser.add_argument("--output", default=None)
    args = parser.parse_args()

    config = load_config(args.config)
    model_path = config["model"]["path"]
    quantization_config = config.get("quantization", {})

    rows = [normalize_item(item) for item in load_dataset(args.benchmark)]
    if args.shuffle:
        rng = random.Random(args.seed)
        rng.shuffle(rows)
    rows = rows[: args.samples]
    checkpoint = Path(args.checkpoint)

    summary = {
        "benchmark": args.benchmark,
        "checkpoint": args.checkpoint,
        "mode": args.mode,
        "samples": len(rows),
        "seed": args.seed,
        "shuffle": args.shuffle,
        "max_new_tokens": args.max_new_tokens,
        "single_budget_multiplier": args.single_budget_multiplier,
        "scores": {},
    }

    base_agent = None
    agent0 = None
    agent1 = None

    if args.mode in ("base", "all"):
        print("Loading base")
        base_agent = load_base_agent(model_path, quantization_config)
        summary["scores"]["base"] = evaluate_base(base_agent, rows, args.max_new_tokens, label="base")
        summary["scores"]["base_budget"] = evaluate_base(
            base_agent,
            rows,
            args.max_new_tokens * args.single_budget_multiplier,
            label="base_budget",
        )
        del base_agent
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    if args.mode in ("agent0", "two_agent", "all"):
        agent0_path = checkpoint / "agent0"
        if not agent0_path.exists():
            raise FileNotFoundError(f"Expected agent0 adapter under {checkpoint}")
        print("Loading agent0")
        agent0 = load_agent(model_path, str(agent0_path), quantization_config)

    if args.mode in ("agent0", "all"):
        summary["scores"]["agent0"] = evaluate_agent0(agent0, rows, args.max_new_tokens)
        summary["scores"]["agent0_budget"] = evaluate_base(
            agent0,
            rows,
            args.max_new_tokens * args.single_budget_multiplier,
            label="agent0_budget",
        )

    if args.mode in ("two_agent", "all"):
        agent1_path = checkpoint / "agent1"
        if not agent1_path.exists():
            raise FileNotFoundError(f"Expected agent1 adapter under {checkpoint}")
        print("Loading agent1")
        agent1 = load_agent(model_path, str(agent1_path), quantization_config)
        summary["scores"]["two_agent"] = evaluate_two_agent(agent0, agent1, rows, args.max_new_tokens)

    compact_scores = {
        name: {
            "accuracy": value["accuracy"],
            "avg_reward": value["avg_reward"],
            "correct": value["correct"],
            "samples": value["samples"],
        }
        for name, value in summary["scores"].items()
    }

    output_path = args.output
    if output_path is None:
        benchmark_name = Path(args.benchmark).stem if "/" in args.benchmark else args.benchmark
        output_path = str(checkpoint / f"benchmark_{benchmark_name}_{args.mode}_{len(rows)}.json")

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print("=" * 60)
    print(f"Benchmark: {args.benchmark}")
    print(f"Samples: {len(rows)}")
    for name, score in compact_scores.items():
        print(
            f"{name}: accuracy={score['accuracy']:.3f} "
            f"({score['correct']}/{score['samples']}), avg_reward={score['avg_reward']:.3f}"
        )
    print(f"Saved: {output_path}")
    print("=" * 60)


if __name__ == "__main__":
    main()

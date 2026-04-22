"""
Two independent QLoRA agents for math debate RL.

This trainer is intentionally separate from the shared-policy Trainer:
agent0 and agent1 each own a full 4-bit base model, LoRA adapter, optimizer,
and checkpoint directory.
"""

import json
import logging
import os
import re
import time
from typing import Dict, Optional, Tuple

import torch
from tqdm import tqdm

from ..envs.math_debate import MathDebateEnv
from ..models.qwen_agent import QwenAgent
from ..rl.grpo import SimpleGRPO

logger = logging.getLogger(__name__)


class TwoAgentQLoRATrainer:
    def __init__(
        self,
        model_path: str,
        output_dir: str,
        lora_config: Optional[Dict] = None,
        quantization_config: Optional[Dict] = None,
        training_config: Optional[Dict] = None,
    ):
        self.model_path = model_path
        self.output_dir = output_dir
        self.lora_config = lora_config or {}
        self.quantization_config = quantization_config or {}
        self.training_config = training_config or {}

        self.num_epochs = int(self.training_config.get("num_epochs", 1))
        self.max_samples = int(self.training_config.get("max_samples", 100))
        self.lr = float(self.training_config.get("learning_rate", 1e-4))
        self.max_seq_len = int(self.training_config.get("max_seq_len", 160))
        self.max_new_tokens = int(self.training_config.get("max_new_tokens", 32))
        self.save_steps = int(self.training_config.get("save_steps", 50))
        self.gradient_accumulation_steps = int(self.training_config.get("gradient_accumulation_steps", 4))
        self.entropy_coeff = float(self.training_config.get("entropy_coeff", 0.005))
        self.agent1_reward_weight = float(self.training_config.get("agent1_reward_weight", 1.0))

        os.makedirs(self.output_dir, exist_ok=True)

        logger.info("Loading agent0 (solver)")
        self.agent0 = self._build_agent()
        self.grpo0 = SimpleGRPO(
            self.agent0.model,
            lr=self.lr,
            entropy_coeff=self.entropy_coeff,
            grad_accum_steps=self.gradient_accumulation_steps,
        )

        logger.info("Loading agent1 (critic)")
        self.agent1 = self._build_agent()
        self.grpo1 = SimpleGRPO(
            self.agent1.model,
            lr=self.lr,
            entropy_coeff=self.entropy_coeff,
            grad_accum_steps=self.gradient_accumulation_steps,
        )

        self.env = None
        self.global_step = 0

    def _build_agent(self) -> QwenAgent:
        agent = QwenAgent(
            model_path=self.model_path,
            torch_dtype=torch.float16,
            lora_config=self.lora_config,
            quantization_config=self.quantization_config,
        )
        if hasattr(agent.model, "config"):
            agent.model.config.use_cache = False
        if hasattr(agent.model, "gradient_checkpointing_enable"):
            agent.model.gradient_checkpointing_enable()
        return agent

    def setup_env(self, dataset_path: str):
        self.env = MathDebateEnv(
            dataset_path=dataset_path,
            max_samples=self.max_samples,
            num_agents=2,
            num_rounds=2,
            communication_sparse=False,
        )

    def _solver_prompt(self, problem: str) -> str:
        return (
            "You are Agent 0, a math solver. Solve the problem step by step "
            "and end with the final answer.\n\n"
            f"Problem: {problem}\n\n"
            "Solution:"
        )

    def _critic_prompt(self, problem: str, solver_answer: str) -> str:
        return (
            "You are Agent 1, a math critic. Review Agent 0's answer. "
            "Point out mistakes and provide a corrected solution if needed.\n\n"
            f"Problem: {problem}\n\n"
            f"Agent 0 answer:\n{solver_answer}\n\n"
            "Critique:"
        )

    def _revision_prompt(self, problem: str, solver_answer: str, critique: str) -> str:
        return (
            "You are Agent 0. Revise your answer using Agent 1's critique. "
            "End with the final answer.\n\n"
            f"Problem: {problem}\n\n"
            f"Original answer:\n{solver_answer}\n\n"
            f"Agent 1 critique:\n{critique}\n\n"
            "Revised solution:"
        )

    def _compute_reward(self, response: str, ground_truth: str) -> float:
        truth_clean = re.sub(r"\\boxed\{([^}]+)\}", r"\1", ground_truth).strip()
        resp_clean = re.sub(r"\\boxed\{([^}]+)\}", r"\1", response).strip()

        if truth_clean == resp_clean:
            return 1.0

        resp_nums = re.findall(r"-?\d+\.?\d*", resp_clean)
        truth_nums = re.findall(r"-?\d+\.?\d*", truth_clean)
        if resp_nums and truth_nums:
            for tn in truth_nums:
                if tn in resp_nums:
                    return 0.8

        if truth_clean and truth_clean.lower() in resp_clean.lower():
            return 0.5

        if "boxed" in resp_clean.lower() or resp_nums:
            return 0.2

        return 0.0

    def _build_training_tensors(
        self,
        agent: QwenAgent,
        prompt: str,
        response: str,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        tokenizer = agent.tokenizer
        device = agent.model.device

        prompt_ids = tokenizer(prompt, return_tensors="pt", add_special_tokens=False)["input_ids"][0]
        response_ids = tokenizer(response, return_tensors="pt", add_special_tokens=False)["input_ids"][0]

        if response_ids.numel() == 0:
            fallback_id = tokenizer.eos_token_id or tokenizer.pad_token_id
            response_ids = torch.tensor([fallback_id], dtype=torch.long)

        input_ids = torch.cat([prompt_ids, response_ids], dim=0)
        prompt_len = prompt_ids.size(0)

        if input_ids.size(0) > self.max_seq_len:
            overflow = input_ids.size(0) - self.max_seq_len
            input_ids = input_ids[-self.max_seq_len :]
            prompt_len = max(0, prompt_len - overflow)

        attention_mask = torch.ones_like(input_ids)
        response_mask = torch.zeros_like(input_ids)
        if prompt_len < input_ids.size(0):
            response_mask[prompt_len:] = 1
        else:
            response_mask[-1] = 1

        return (
            input_ids.unsqueeze(0).to(device),
            attention_mask.unsqueeze(0).to(device),
            response_mask.unsqueeze(0).to(device),
        )

    def _update_agent(self, agent: QwenAgent, grpo: SimpleGRPO, prompt: str, response: str, reward: float):
        input_ids, attention_mask, response_mask = self._build_training_tensors(agent, prompt, response)
        rewards = torch.tensor([reward], dtype=torch.float32, device=input_ids.device)
        return grpo.update(
            input_ids=input_ids,
            attention_mask=attention_mask,
            response_mask=response_mask,
            rewards=rewards,
        )

    def train(self) -> Dict:
        if self.env is None:
            raise RuntimeError("Call setup_env() before train().")

        best_reward = -1.0
        epoch_rewards = []

        for epoch in range(self.num_epochs):
            obs_list = self.env.reset()
            obs = obs_list[0]
            epoch_reward = 0.0
            epoch_agent0_loss = 0.0
            epoch_agent1_loss = 0.0
            start = time.time()

            pbar = tqdm(range(len(self.env.data)), desc=f"Two-agent epoch {epoch + 1}")
            for step in pbar:
                problem = obs["problem"]
                ground_truth = obs["ground_truth"]

                prompt0_initial = self._solver_prompt(problem)
                answer0_initial = self.agent0.generate(prompt0_initial, max_new_tokens=self.max_new_tokens)

                prompt1 = self._critic_prompt(problem, answer0_initial)
                critique1 = self.agent1.generate(prompt1, max_new_tokens=self.max_new_tokens)

                prompt0_final = self._revision_prompt(problem, answer0_initial, critique1)
                answer0_final = self.agent0.generate(prompt0_final, max_new_tokens=self.max_new_tokens)

                team_reward = self._compute_reward(answer0_final, ground_truth)
                agent0_update = self._update_agent(
                    self.agent0,
                    self.grpo0,
                    prompt0_final,
                    answer0_final,
                    team_reward,
                )
                agent1_update = self._update_agent(
                    self.agent1,
                    self.grpo1,
                    prompt1,
                    critique1,
                    team_reward * self.agent1_reward_weight,
                )

                epoch_reward += team_reward
                epoch_agent0_loss += agent0_update["total_loss"]
                epoch_agent1_loss += agent1_update["total_loss"]
                self.global_step += 1

                obs_list, _, done, _ = self.env.step([answer0_final, critique1])
                if not done:
                    obs = obs_list[0]

                pbar.set_postfix(
                    {
                        "reward": f"{team_reward:.2f}",
                        "avg": f"{epoch_reward / (step + 1):.3f}",
                        "a0_loss": f"{agent0_update['total_loss']:.3f}",
                        "a1_loss": f"{agent1_update['total_loss']:.3f}",
                    }
                )

                if self.global_step % self.save_steps == 0:
                    self.save_checkpoint(f"step_{self.global_step}")

            avg_reward = epoch_reward / max(1, len(self.env.data))
            epoch_rewards.append(avg_reward)

            if avg_reward > best_reward:
                best_reward = avg_reward
                self.save_checkpoint("best")

            logger.info(
                "Epoch %s done | reward=%.3f | agent0_loss=%.3f | agent1_loss=%.3f | time=%.1fs",
                epoch + 1,
                avg_reward,
                epoch_agent0_loss / max(1, len(self.env.data)),
                epoch_agent1_loss / max(1, len(self.env.data)),
                time.time() - start,
            )

        self.save_checkpoint("final")

        return {
            "avg_reward": sum(epoch_rewards) / max(1, len(epoch_rewards)),
            "best_reward": best_reward,
            "total_steps": self.global_step,
        }

    def save_checkpoint(self, name: str):
        path = os.path.join(self.output_dir, f"checkpoint_{name}")
        agent0_path = os.path.join(path, "agent0")
        agent1_path = os.path.join(path, "agent1")
        os.makedirs(path, exist_ok=True)

        self.agent0.save(agent0_path)
        self.agent1.save(agent1_path)

        info = {
            "global_step": self.global_step,
            "name": name,
            "lr": self.lr,
            "timestamp": time.time(),
            "max_seq_len": self.max_seq_len,
            "max_new_tokens": self.max_new_tokens,
            "agent1_reward_weight": self.agent1_reward_weight,
        }
        with open(os.path.join(path, "train_info.json"), "w", encoding="utf-8") as f:
            json.dump(info, f, indent=2)


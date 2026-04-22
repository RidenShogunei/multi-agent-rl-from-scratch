"""
Training orchestration for single-agent and multi-agent debate settings.
"""

import json
import logging
import os
import re
import time
from typing import Dict, List, Optional, Tuple

import torch
from tqdm import tqdm

from ..envs.math_debate import MathDebateEnv, SingleAgentEnv
from ..models.qwen_agent import QwenAgent
from ..rl.grpo import SimpleGRPO

logger = logging.getLogger(__name__)


class Trainer:
    """
    Unified trainer.

    Stage 1: Single-agent RL
    Stage 2: Dual-agent debate with sparse communication
    """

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

        self.num_epochs = int(self.training_config.get("num_epochs", 3))
        self.max_samples = int(self.training_config.get("max_samples", 500))
        self.batch_size = int(self.training_config.get("batch_size", 1))
        self.lr = float(self.training_config.get("learning_rate", 1e-4))
        self.max_seq_len = int(self.training_config.get("max_seq_len", 192))
        self.max_new_tokens = int(self.training_config.get("max_new_tokens", 64))
        self.save_steps = int(self.training_config.get("save_steps", 100))
        self.communication_sparse = bool(self.training_config.get("communication_sparse", True))
        self.gradient_accumulation_steps = int(self.training_config.get("gradient_accumulation_steps", 4))
        self.entropy_coeff = float(self.training_config.get("entropy_coeff", 0.01))

        logger.info("Initializing trainer...")
        self.agent = QwenAgent(
            model_path=model_path,
            torch_dtype=torch.float16,
            lora_config=lora_config,
            quantization_config=quantization_config,
        )

        # 8GB-friendly training defaults
        if hasattr(self.agent.model, "config"):
            self.agent.model.config.use_cache = False
        if hasattr(self.agent.model, "gradient_checkpointing_enable"):
            self.agent.model.gradient_checkpointing_enable()

        self.grpo = SimpleGRPO(
            model=self.agent.model,
            lr=self.lr,
            entropy_coeff=self.entropy_coeff,
            grad_accum_steps=self.gradient_accumulation_steps,
        )

        self.env = None
        self.global_step = 0
        self.history: List[Dict] = []

        os.makedirs(output_dir, exist_ok=True)
        logger.info("Trainer initialized")

    def setup_env(self, dataset_path: str, env_type: str = "single"):
        if env_type == "single":
            self.env = SingleAgentEnv(dataset_path=dataset_path, max_samples=self.max_samples)
        elif env_type == "multi":
            self.env = MathDebateEnv(
                dataset_path=dataset_path,
                max_samples=self.max_samples,
                num_agents=2,
                num_rounds=2,
                communication_sparse=self.communication_sparse,
            )
        else:
            raise ValueError(f"Unknown env_type: {env_type}")

        logger.info(f"Environment ready: {env_type}")

    def _build_prompt(self, problem: str) -> str:
        return (
            "请解决以下数学问题。给出你的解答步骤和最终答案。\n\n"
            f"问题: {problem}\n\n"
            "解答："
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

        if truth_clean.lower() in resp_clean.lower():
            return 0.5

        if "boxed" in resp_clean.lower() or resp_nums:
            return 0.2

        return 0.0

    def _build_training_tensors(self, prompt: str, response: str) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        tokenizer = self.agent.tokenizer
        device = self.agent.model.device

        prompt_ids = tokenizer(prompt, return_tensors="pt", add_special_tokens=False)["input_ids"][0]
        response_ids = tokenizer(response, return_tensors="pt", add_special_tokens=False)["input_ids"][0]

        if response_ids.numel() == 0:
            fallback_id = tokenizer.eos_token_id or tokenizer.pad_token_id
            if fallback_id is None:
                raise ValueError("Tokenizer has neither eos_token_id nor pad_token_id")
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
            # ensure at least one token contributes to loss
            response_mask[-1] = 1

        return (
            input_ids.unsqueeze(0).to(device),
            attention_mask.unsqueeze(0).to(device),
            response_mask.unsqueeze(0).to(device),
        )

    def _rl_update(self, prompt: str, response: str, reward: float) -> Dict[str, float]:
        input_ids, attention_mask, response_mask = self._build_training_tensors(prompt, response)
        rewards = torch.tensor([reward], dtype=torch.float32, device=input_ids.device)

        return self.grpo.update(
            input_ids=input_ids,
            attention_mask=attention_mask,
            response_mask=response_mask,
            rewards=rewards,
        )

    def train_single_agent(self) -> Dict:
        logger.info("Start single-agent training")

        epoch_rewards = []
        best_reward = -1.0

        for epoch in range(self.num_epochs):
            logger.info(f"Epoch {epoch + 1}/{self.num_epochs}")

            obs = self.env.reset()
            epoch_start = time.time()
            epoch_steps = 0
            epoch_reward = 0.0
            epoch_loss = 0.0

            pbar = tqdm(range(len(self.env)), desc=f"Epoch {epoch + 1}")
            for step in pbar:
                prompt = self._build_prompt(obs["problem"])
                response = self.agent.generate(prompt, max_new_tokens=self.max_new_tokens)

                reward = self._compute_reward(response, obs["final_answer"])
                update_info = self._rl_update(prompt, response, reward)

                epoch_reward += reward
                epoch_loss += update_info["total_loss"]

                obs, _, done, info = self.env.step(response)

                pbar.set_postfix(
                    {
                        "reward": f"{reward:.2f}",
                        "avg_reward": f"{epoch_reward / (step + 1):.3f}",
                        "loss": f"{update_info['total_loss']:.3f}",
                    }
                )

                self.global_step += 1
                epoch_steps += 1

                if self.global_step % self.save_steps == 0:
                    self.save_checkpoint(f"step_{self.global_step}")

            avg_reward = epoch_reward / max(1, epoch_steps)
            avg_loss = epoch_loss / max(1, epoch_steps)
            epoch_rewards.append(avg_reward)

            if avg_reward > best_reward:
                best_reward = avg_reward
                self.save_checkpoint("best")

            elapsed = time.time() - epoch_start
            logger.info(
                f"Epoch {epoch + 1} done | avg_reward={avg_reward:.3f} | avg_loss={avg_loss:.3f} | time={elapsed:.1f}s"
            )

        self.save_checkpoint("final")

        return {
            "avg_reward": sum(epoch_rewards) / max(1, len(epoch_rewards)),
            "best_reward": best_reward,
            "total_steps": self.global_step,
        }

    def train_multi_agent_debate(self) -> Dict:
        logger.info("Start dual-agent debate training")

        epoch_rewards = []
        comm_decisions = []
        best_reward = -1.0

        for epoch in range(self.num_epochs):
            logger.info(f"Epoch {epoch + 1}/{self.num_epochs}")

            obs_list = self.env.reset()
            obs = obs_list[0]

            epoch_reward = 0.0
            epoch_steps = 0
            epoch_loss = 0.0
            epoch_start = time.time()

            pbar = tqdm(range(len(self.env.data)), desc=f"Epoch {epoch + 1}")
            for step in pbar:
                problem = obs["problem"]

                prompt_a1 = self.env.build_debate_prompt(problem, agent_id=0)
                response_a1 = self.agent.generate(prompt_a1, max_new_tokens=self.max_new_tokens)

                should_communicate = self.env.should_use_communication(problem)
                comm_decisions.append(1 if should_communicate else 0)

                if should_communicate:
                    prompt_b1 = self.env.build_debate_prompt(problem, agent_id=1, other_response=response_a1)
                    response_b1 = self.agent.generate(prompt_b1, max_new_tokens=self.max_new_tokens)

                    prompt_a2 = self.env.build_debate_prompt(problem, agent_id=0, other_response=response_b1)
                    final_prompt = prompt_a2
                    final_response = self.agent.generate(final_prompt, max_new_tokens=self.max_new_tokens)
                else:
                    final_prompt = prompt_a1
                    final_response = response_a1

                reward = self._compute_reward(final_response, obs["ground_truth"])
                update_info = self._rl_update(final_prompt, final_response, reward)

                epoch_reward += reward
                epoch_loss += update_info["total_loss"]

                obs_list, rewards, done, info = self.env.step([final_response, ""])
                if not done:
                    obs = obs_list[0]

                window = comm_decisions[-50:]
                comm_recent = sum(window) / max(1, len(window))
                pbar.set_postfix(
                    {
                        "reward": f"{reward:.2f}",
                        "comm": f"{comm_recent:.2f}",
                        "avg": f"{epoch_reward / (step + 1):.3f}",
                        "loss": f"{update_info['total_loss']:.3f}",
                    }
                )

                self.global_step += 1
                epoch_steps += 1

                if self.global_step % self.save_steps == 0:
                    self.save_checkpoint(f"step_{self.global_step}")

            avg_reward = epoch_reward / max(1, epoch_steps)
            avg_loss = epoch_loss / max(1, epoch_steps)
            comm_rate = sum(comm_decisions) / max(1, len(comm_decisions))
            epoch_rewards.append(avg_reward)

            if avg_reward > best_reward:
                best_reward = avg_reward
                self.save_checkpoint("best")

            elapsed = time.time() - epoch_start
            logger.info(
                f"Epoch {epoch + 1} done | reward={avg_reward:.3f} | loss={avg_loss:.3f} | comm_rate={comm_rate:.1%} | time={elapsed:.1f}s"
            )

        self.save_checkpoint("final")

        return {
            "avg_reward": sum(epoch_rewards) / max(1, len(epoch_rewards)),
            "best_reward": best_reward,
            "comm_rate": sum(comm_decisions) / max(1, len(comm_decisions)),
            "total_steps": self.global_step,
        }

    def save_checkpoint(self, name: str):
        path = os.path.join(self.output_dir, f"checkpoint_{name}")
        self.agent.save(path)

        info = {
            "global_step": self.global_step,
            "name": name,
            "lr": self.lr,
            "timestamp": time.time(),
            "grad_accum": self.gradient_accumulation_steps,
            "max_seq_len": self.max_seq_len,
        }
        with open(os.path.join(path, "train_info.json"), "w", encoding="utf-8") as f:
            json.dump(info, f, indent=2)

        logger.info(f"Checkpoint saved: {name}")

    def load_checkpoint(self, path: str):
        from peft import PeftModel

        self.agent.model = PeftModel.from_pretrained(self.agent.model, path, is_trainable=True)
        logger.info(f"Checkpoint loaded: {path}")

    def evaluate(self, num_samples: int = 100) -> Dict:
        logger.info(f"Evaluating model (samples={num_samples})")

        correct = 0
        total = 0

        for i in range(num_samples):
            if i >= len(self.env.data):
                break

            item = self.env.data[i]
            problem = item.get("problem", item.get("prompt", ""))
            ground_truth = item.get("final_answer", item.get("answer", ""))

            prompt = self._build_prompt(problem)
            response = self.agent.generate(prompt, max_new_tokens=self.max_new_tokens)

            reward = self._compute_reward(response, ground_truth)
            if reward > 0.5:
                correct += 1
            total += 1

        accuracy = correct / total if total > 0 else 0.0
        logger.info(f"Eval result: accuracy={accuracy:.3f} ({correct}/{total})")

        return {"accuracy": accuracy, "correct": correct, "total": total}

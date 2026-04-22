"""
GRPO implementations used in this project.
"""

import logging
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

logger = logging.getLogger(__name__)


class GRPO:
    """
    Full GRPO-style update with PPO clip and KL regularization.
    """

    def __init__(
        self,
        model: nn.Module,
        lr: float = 1e-4,
        beta: float = 0.1,
        gamma: float = 1.0,
        epsilon: float = 0.2,
    ):
        self.model = model
        trainable_params = [p for p in model.parameters() if p.requires_grad]
        self.optimizer = torch.optim.AdamW(trainable_params, lr=lr)

        self.beta = beta
        self.gamma = gamma
        self.epsilon = epsilon

        logger.info(f"GRPO initialized (lr={lr}, beta={beta}, epsilon={epsilon})")

    def compute_log_probs(
        self,
        input_ids: torch.Tensor,
        action_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        outputs = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            use_cache=False,
        )

        logits = outputs.logits
        log_probs = F.log_softmax(logits, dim=-1)
        action_log_probs = log_probs.gather(-1, action_ids.unsqueeze(-1)).squeeze(-1)
        return action_log_probs.mean(dim=-1)

    def compute_rewards(self, responses: List[str], ground_truths: List[str]) -> torch.Tensor:
        import re

        rewards = []
        for response, truth in zip(responses, ground_truths):
            truth_clean = re.sub(r"\\boxed\{([^}]+)\}", r"\1", truth).strip()
            rewards.append(1.0 if truth_clean in response else -0.1)

        return torch.tensor(rewards, dtype=torch.float32)

    def compute_advantage(self, rewards: torch.Tensor, baseline: str = "group_mean") -> torch.Tensor:
        if baseline == "group_mean":
            advantages = rewards - rewards.mean()
        else:
            advantages = rewards

        adv_std = advantages.std(unbiased=False)
        if adv_std > 1e-8:
            advantages = (advantages - advantages.mean()) / (adv_std + 1e-8)

        return advantages

    def update(
        self,
        input_ids: torch.Tensor,
        action_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        old_log_probs: torch.Tensor,
        advantages: torch.Tensor,
    ) -> Dict[str, float]:
        new_log_probs = self.compute_log_probs(input_ids, action_ids, attention_mask)
        ratio = torch.exp(new_log_probs - old_log_probs.detach())

        surr1 = ratio * advantages
        surr2 = torch.clamp(ratio, 1 - self.epsilon, 1 + self.epsilon) * advantages

        policy_loss = -torch.min(surr1, surr2).mean()
        kl_loss = (old_log_probs - new_log_probs).mean()
        loss = policy_loss + self.beta * kl_loss

        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()

        trainable_params = [p for p in self.model.parameters() if p.requires_grad]
        torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=1.0)

        self.optimizer.step()

        return {
            "policy_loss": policy_loss.item(),
            "kl_loss": kl_loss.item(),
            "total_loss": loss.item(),
            "ratio_mean": ratio.mean().item(),
        }


class SimpleGRPO:
    """
    Lightweight policy-gradient style update for small-GPU training.

    Key behavior:
    - only response tokens contribute to optimization
    - supports gradient accumulation
    - keeps optimizer on trainable params only (LoRA-friendly)
    """

    def __init__(
        self,
        model: nn.Module,
        lr: float = 1e-4,
        entropy_coeff: float = 0.01,
        grad_accum_steps: int = 1,
    ):
        self.model = model
        trainable_params = [p for p in model.parameters() if p.requires_grad]
        self.optimizer = torch.optim.AdamW(trainable_params, lr=lr)

        self.entropy_coeff = entropy_coeff
        self.grad_accum_steps = max(1, int(grad_accum_steps))
        self._micro_step = 0

        logger.info(f"SimpleGRPO initialized (lr={lr}, grad_accum={self.grad_accum_steps})")

    def compute_response_logprobs(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        response_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        outputs = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            use_cache=False,
        )

        logits = outputs.logits

        # token t predicts token t+1
        shift_logits = logits[..., :-1, :].contiguous()
        shift_labels = input_ids[..., 1:].contiguous()
        shift_response_mask = response_mask[..., 1:].contiguous().float()

        log_probs = F.log_softmax(shift_logits, dim=-1)
        action_log_probs = log_probs.gather(-1, shift_labels.unsqueeze(-1)).squeeze(-1)

        resp_token_counts = shift_response_mask.sum(dim=-1).clamp(min=1.0)
        masked_log_probs = action_log_probs * shift_response_mask
        log_probs_mean = masked_log_probs.sum(dim=-1) / resp_token_counts

        probs = torch.softmax(shift_logits, dim=-1)
        entropy_per_token = -(probs * log_probs).sum(dim=-1)
        entropy_mean = (entropy_per_token * shift_response_mask).sum(dim=-1) / resp_token_counts

        return log_probs_mean, entropy_mean

    def update(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        response_mask: torch.Tensor,
        rewards: torch.Tensor,
        old_log_probs: Optional[torch.Tensor] = None,
    ) -> Dict[str, float]:
        log_probs, entropy = self.compute_response_logprobs(input_ids, attention_mask, response_mask)

        if old_log_probs is not None:
            advantage = log_probs.detach() - old_log_probs.detach()
        else:
            advantage = rewards

        adv_std = advantage.std(unbiased=False)
        if adv_std > 1e-8:
            advantage = (advantage - advantage.mean()) / (adv_std + 1e-8)

        policy_loss = -(log_probs * advantage.detach()).mean()
        entropy_loss = -entropy.mean() * self.entropy_coeff
        loss = policy_loss + entropy_loss

        if self._micro_step == 0:
            self.optimizer.zero_grad(set_to_none=True)

        (loss / self.grad_accum_steps).backward()
        self._micro_step += 1

        stepped = False
        if self._micro_step >= self.grad_accum_steps:
            trainable_params = [p for p in self.model.parameters() if p.requires_grad]
            torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=1.0)
            self.optimizer.step()
            self.optimizer.zero_grad(set_to_none=True)
            self._micro_step = 0
            stepped = True

        return {
            "policy_loss": policy_loss.item(),
            "entropy_loss": entropy_loss.item(),
            "total_loss": loss.item(),
            "avg_reward": rewards.mean().item(),
            "avg_entropy": entropy.mean().item(),
            "optimizer_step": 1.0 if stepped else 0.0,
        }

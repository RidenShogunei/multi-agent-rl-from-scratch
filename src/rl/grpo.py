"""
GRPO (Group Relative Policy Optimization) 实现

参考: https://arxiv.org/abs/2402.03300

GRPO 是一种简化的 PPO 变体，用于 LLM 对齐。
核心思想：
- 不需要 Critic 模型
- 使用 group relative advantage estimation
- 采样多个回复，计算相对优势
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, List, Optional, Tuple
import logging

logger = logging.getLogger(__name__)


class GRPO:
    """
    GRPO 算法实现
    
    与 PPO 的区别：
    - 不需要单独的 Critic
    - 使用采样回复的相对奖励计算优势
    - 更简单，显存更友好
    """
    
    def __init__(
        self,
        model: nn.Module,
        lr: float = 1e-4,
        beta: float = 0.1,  # KL 散度系数
        gamma: float = 1.0,  # 折扣因子
        epsilon: float = 0.2,  # PPO clip 参数
    ):
        self.model = model
        self.optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
        
        self.beta = beta  # KL 惩罚系数
        self.gamma = gamma
        self.epsilon = epsilon
        
        logger.info(f"🔧 GRPO 初始化 (lr={lr}, beta={beta}, epsilon={epsilon})")
    
    def compute_log_probs(
        self,
        input_ids: torch.Tensor,
        action_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        计算 action 的 log_prob
        
        Args:
            input_ids: [batch, seq_len] 输入 token
            action_ids: [batch, seq_len] 动作 token（与 input_ids 相同偏移一位）
            attention_mask: [batch, seq_len] 注意力掩码
        
        Returns:
            log_probs: [batch] 每个样本的 log_prob
        """
        outputs = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            use_cache=False
        )
        
        logits = outputs.logits  # [batch, seq, vocab]
        
        # 计算 log softmax
        log_probs = F.log_softmax(logits, dim=-1)
        
        # Gather action 对应的 log prob
        # action_ids 应该是 [batch, seq_len]，对应每个位置的 action
        action_log_probs = log_probs.gather(-1, action_ids.unsqueeze(-1)).squeeze(-1)
        
        # 取平均（或 sum）
        return action_log_probs.mean(dim=-1)
    
    def compute_rewards(
        self,
        responses: List[str],
        ground_truths: List[str]
    ) -> torch.Tensor:
        """
        计算奖励
        
        简化版：使用规则判断答案是否正确
        实际项目中可以使用更复杂的 reward model
        """
        import re
        
        rewards = []
        for response, truth in zip(responses, ground_truths):
            # 简单匹配
            truth_clean = re.sub(r'\\boxed\{([^}]+)\}', r'\1', truth).strip()
            
            if truth_clean in response:
                rewards.append(1.0)
            else:
                rewards.append(-0.1)  # 错误答案有轻微惩罚
        
        return torch.tensor(rewards, dtype=torch.float32)
    
    def compute_advantage(
        self,
        rewards: torch.Tensor,
        baseline: str = "group_mean"
    ) -> torch.Tensor:
        """
        计算 Advantage
        
        Args:
            rewards: [batch] 奖励
            baseline: 基线计算方式
                - "group_mean": 使用组内平均作为 baseline
                - "running": 使用移动平均作为 baseline
        
        Returns:
            advantages: [batch] 优势估计
        """
        if baseline == "group_mean":
            # GRPO: 使用组内均值作为 baseline
            # 假设每个 prompt 采样了多个回复
            # advantage = r_i - mean(r_group)
            mean_reward = rewards.mean()
            advantages = rewards - mean_reward
        else:
            advantages = rewards
        
        # 标准化（可选）
        if advantages.std() > 1e-8:
            advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
        
        return advantages
    
    def update(
        self,
        input_ids: torch.Tensor,
        action_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        old_log_probs: torch.Tensor,
        advantages: torch.Tensor
    ) -> Dict[str, float]:
        """
        执行一次 GRPO 更新
        
        Args:
            input_ids: 输入 token
            action_ids: 动作 token
            attention_mask: 注意力掩码
            old_log_probs: 旧策略的 log probability
            advantages: 优势估计
        
        Returns:
            loss 信息
        """
        # 计算新策略的 log prob
        new_log_probs = self.compute_log_probs(input_ids, action_ids, attention_mask)
        
        # 计算比率
        ratio = torch.exp(new_log_probs - old_log_probs.detach())
        
        # PPO-style clip
        # surrogate loss = -min(ratio * advantage, clip(ratio, 1-eps, 1+eps) * advantage)
        surr1 = ratio * advantages
        surr2 = torch.clamp(ratio, 1 - self.epsilon, 1 + self.epsilon) * advantages
        
        # 策略损失
        policy_loss = -torch.min(surr1, surr2).mean()
        
        # KL 散度损失（可选）
        # KL(old || new) ≈ log(ratio)
        kl_loss = (old_log_probs - new_log_probs).mean()
        
        # 总损失
        loss = policy_loss + self.beta * kl_loss
        
        # 反向传播
        self.optimizer.zero_grad()
        loss.backward()
        
        # 梯度裁剪
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
        
        self.optimizer.step()
        
        return {
            "policy_loss": policy_loss.item(),
            "kl_loss": kl_loss.item(),
            "total_loss": loss.item(),
            "ratio_mean": ratio.mean().item()
        }


class SimpleGRPO:
    """
    简化版 GRPO（用于 Stage 1 单 Agent 训练）
    
    不需要输入输出 token 匹配，直接用语言模型 loss 计算
    """
    
    def __init__(
        self,
        model: nn.Module,
        lr: float = 1e-4,
        entropy_coeff: float = 0.01
    ):
        self.model = model
        self.optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
        self.entropy_coeff = entropy_coeff
        
        logger.info(f"🔧 SimpleGRPO 初始化 (lr={lr})")
    
    def compute_response_logprobs(
        self,
        input_ids: torch.Tensor,
        response_ids: torch.Tensor,
        attention_mask: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        计算回复部分的 log prob
        
        Returns:
            log_probs: [batch] 每个样本的 log prob
            entropy: [batch] 每个样本的熵（用于探索奖励）
        """
        outputs = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            use_cache=False
        )
        
        logits = outputs.logits  # [batch, seq, vocab]
        
        # 移到 response 部分开始的位置
        # 假设 input_ids 包含了 prompt + response
        # 我们只计算 response 部分的 loss
        
        # Shift logits and labels
        shift_logits = logits[..., :-1, :].contiguous()
        shift_labels = response_ids[..., 1:].contiguous()
        
        # 计算 log prob
        log_probs = F.log_softmax(shift_logits, dim=-1)
        action_log_probs = log_probs.gather(-1, shift_labels.unsqueeze(-1)).squeeze(-1)
        
        # 计算熵
        probs = torch.softmax(logits, dim=-1)
        entropy = -(probs * log_probs).sum(dim=-1)
        
        # 取平均
        log_probs_mean = action_log_probs.mean(dim=-1)
        entropy_mean = entropy.mean(dim=-1)
        
        return log_probs_mean, entropy_mean
    
    def update(
        self,
        input_ids: torch.Tensor,
        response_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        rewards: torch.Tensor,
        old_log_probs: Optional[torch.Tensor] = None
    ) -> Dict[str, float]:
        """
        简化版更新
        
        Args:
            input_ids: 完整输入 (prompt + response)
            response_ids: 回复部分的 token
            attention_mask: 注意力掩码
            rewards: [batch] 奖励
            old_log_probs: 旧策略的 log prob（可选）
        """
        # 计算当前策略的 log prob
        log_probs, entropy = self.compute_response_logprobs(
            input_ids, response_ids, attention_mask
        )
        
        # 计算优势（使用 group relative）
        if old_log_probs is not None:
            # 相对优势
            advantage = log_probs.detach() - old_log_probs.detach()
        else:
            # 使用 reward 作为 advantage
            advantage = rewards
        
        # 标准化
        if advantage.std() > 1e-8:
            advantage = (advantage - advantage.mean()) / (advantage.std() + 1e-8)
        
        # 策略梯度损失
        policy_loss = -(log_probs * advantage.detach()).mean()
        
        # 熵奖励（鼓励探索）
        entropy_loss = -entropy.mean() * self.entropy_coeff
        
        # 总损失
        loss = policy_loss + entropy_loss
        
        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
        self.optimizer.step()
        
        return {
            "policy_loss": policy_loss.item(),
            "entropy_loss": entropy_loss.item(),
            "total_loss": loss.item(),
            "avg_reward": rewards.mean().item(),
            "avg_entropy": entropy.mean().item()
        }
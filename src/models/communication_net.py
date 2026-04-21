"""
通信决策网络 (Communication Decision Network)
决定 Agent 是否应该与另一个 Agent 通信

核心思想：不是所有问题都需要通信
- 简单问题：直接回答，不需要讨论
- 复杂问题：需要多 agent 协作讨论
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Tuple
import logging

logger = logging.getLogger(__name__)


class CommunicationNet(nn.Module):
    """
    通信决策网络
    
    输入: 问题 embedding + Agent 当前状态
    输出: 二分类决策 (通信 / 不通信)
    
    训练目标: 最小化通信开销，最大化任务奖励
    """
    
    def __init__(
        self,
        hidden_size: int = 256,
        num_layers: int = 2,
        dropout: float = 0.1
    ):
        super().__init__()
        
        # 简单的 MLP 用于通信决策
        layers = []
        input_size = hidden_size  # 假设输入是问题的 embedding
        
        for i in range(num_layers):
            layers.append(nn.Linear(input_size, hidden_size))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(dropout))
            input_size = hidden_size
        
        self.encoder = nn.Sequential(*layers)
        
        # 通信决策头：二分类
        self.decision_head = nn.Linear(hidden_size, 1)  # 输出 logit
        
        # 通信内容编码器（如果要通信，生成通信内容）
        self.content_encoder = nn.Linear(hidden_size, hidden_size)
        
        logger.info("📡 CommunicationNet 初始化完成")
    
    def forward(
        self,
        problem_embedding: torch.Tensor,
        agent_state: torch.Tensor = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        前向传播
        
        Args:
            problem_embedding: [batch, hidden_size] 问题的 embedding
            agent_state: [batch, hidden_size] Agent 当前状态（可选）
        
        Returns:
            decision_logits: [batch, 1] 通信决策的 logit
            communication_prob: [batch, 1] 通信的概率
        """
        if agent_state is not None:
            # 拼接问题 embedding 和 Agent 状态
            x = torch.cat([problem_embedding, agent_state], dim=-1)
        else:
            x = problem_embedding
        
        # 编码
        encoded = self.encoder(x)
        
        # 决策
        decision_logits = self.decision_head(encoded)
        communication_prob = torch.sigmoid(decision_logits)
        
        return decision_logits, communication_prob
    
    def encode_communication_content(
        self,
        problem_embedding: torch.Tensor,
        agent_response: torch.Tensor
    ) -> torch.Tensor:
        """
        编码通信内容（如果决定通信）
        
        将 Agent 的回答编码成可用于通信的向量
        """
        combined = torch.cat([problem_embedding, agent_response], dim=-1)
        return self.content_encoder(combined)
    
    def should_communicate(
        self,
        problem_embedding: torch.Tensor,
        threshold: float = 0.5,
        agent_state: torch.Tensor = None
    ) -> bool:
        """
        判断是否应该通信（确定性版本）
        
        Args:
            problem_embedding: 问题 embedding
            threshold: 决策阈值
            agent_state: Agent 状态
        
        Returns:
            True if should communicate, False otherwise
        """
        with torch.no_grad():
            _, prob = self.forward(problem_embedding, agent_state)
            return prob.item() > threshold


class CommunicationSparseTrainer:
    """
    通信稀疏化训练器
    
    训练策略:
    - 使用 REINFORCE 算法优化通信决策
    - 奖励 = 任务奖励 - 通信成本
    """
    
    def __init__(
        self,
        comm_net: nn.Module,
        lr: float = 1e-4,
        communication_cost: float = 0.1
    ):
        self.comm_net = comm_net
        self.optimizer = torch.optim.Adam(comm_net.parameters(), lr=lr)
        self.communication_cost = communication_cost
        
        logger.info(f"🔧 CommunicationSparseTrainer 初始化完成 (cost={communication_cost})")
    
    def update(
        self,
        problem_embeddings: torch.Tensor,
        task_rewards: torch.Tensor,
        decisions: torch.Tensor,
        log_probs: torch.Tensor
    ) -> Dict[str, float]:
        """
        更新通信决策网络
        
        Args:
            problem_embeddings: [batch, hidden_size] 问题 embedding
            task_rewards: [batch] 任务奖励
            decisions: [batch] 通信决策 (0 或 1)
            log_probs: [batch] 通信决策的 log probability
        
        Returns:
            loss 值
        """
        # 通信成本：鼓励减少不必要的通信
        # 奖励 = 任务奖励 - communication_cost * decision
        adjusted_rewards = task_rewards - self.communication_cost * decisions.float()
        
        # REINFORCE: policy gradient
        # loss = -log_prob * advantage
        # advantage = adjusted_reward - baseline
        baseline = adjusted_rewards.mean()
        advantages = adjusted_rewards - baseline
        
        # Policy gradient loss
        loss = -(log_probs * advantages.detach()).mean()
        
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        
        return {
            "comm_loss": loss.item(),
            "avg_reward": task_rewards.mean().item(),
            "avg_decision": decisions.float().mean().item()
        }
    
    def get_decision(
        self,
        problem_embedding: torch.Tensor,
        temperature: float = 1.0
    ) -> Tuple[int, float]:
        """
        获取通信决策（带随机性）
        
        Args:
            problem_embedding: 问题 embedding
            temperature: 温度参数（越高越随机）
        
        Returns:
            decision: 0 或 1
            prob: 原始概率
        """
        logits, prob = self.comm_net(problem_embedding.unsqueeze(0))
        
        # 添加温度
        logits = logits / temperature
        prob = torch.sigmoid(logits)
        
        # 采样
        decision = torch.bernoulli(prob).item()
        
        return int(decision), prob.item()
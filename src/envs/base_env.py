"""
基础环境接口
定义 RL 环境中 Agent 与环境交互的标准方式
"""

from abc import ABC, abstractmethod
from typing import Dict, Any, Tuple, List
import numpy as np


class BaseEnv(ABC):
    """
    RL 环境基类
    
    定义 Agent 与环境交互的标准接口：
    - reset(): 重置环境，返回初始观察
    - step(action): 执行动作，返回 (next_obs, reward, done, info)
    """
    
    @abstractmethod
    def reset(self) -> Any:
        """重置环境，返回初始观察"""
        pass
    
    @abstractmethod
    def step(self, action: Any) -> Tuple[Any, float, bool, Dict]:
        """
        执行动作
        
        Args:
            action: Agent 执行的动作
        
        Returns:
            next_obs: 下一个观察
            reward: 奖励
            done: 是否结束
            info: 附加信息
        """
        pass
    
    @abstractmethod
    def get_obs_dim(self) -> int:
        """获取观察空间维度"""
        pass
    
    @abstractmethod
    def get_action_dim(self) -> int:
        """获取动作空间维度"""
        pass
    
    @property
    @abstractmethod
    def name(self) -> str:
        """环境名称"""
        pass


class MultiAgentEnv(ABC):
    """
    多 Agent 环境基类
    
    支持多个 Agent 在同一个环境中交互
    """
    
    @abstractmethod
    def reset(self) -> List[Any]:
        """重置环境，返回所有 Agent 的初始观察"""
        pass
    
    @abstractmethod
    def step(
        self,
        actions: List[Any]
    ) -> Tuple[List[Any], List[float], bool, Dict]:
        """
        执行多个 Agent 的动作
        
        Returns:
            observations: 所有 Agent 的观察
            rewards: 所有 Agent 的奖励
            done: 是否结束
            info: 附加信息
        """
        pass
    
    @abstractmethod
    def get_num_agents(self) -> int:
        """获取 Agent 数量"""
        pass


class CommunicationEnv(ABC):
    """
    带通信的多 Agent 环境
    
    在 MultiAgentEnv 基础上增加通信机制
    """
    
    @abstractmethod
    def send_message(
        self,
        from_agent: int,
        to_agent: int,
        message: Any
    ) -> None:
        """从 from_agent 发送消息到 to_agent"""
        pass
    
    @abstractmethod
    def receive_message(self, agent_id: int) -> List[Any]:
        """Agent 接收消息"""
        pass
    
    @abstractmethod
    def get_observation_with_messages(
        self,
        agent_id: int,
        raw_obs: Any
    ) -> Any:
        """获取包含消息的观察（用于 Agent 决策）"""
        pass
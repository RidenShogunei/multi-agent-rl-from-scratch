"""
数学辩论环境
双 Agent 通过辩论解决数学问题
"""

import json
import random
import re
from typing import Dict, List, Tuple, Any, Optional
import logging

from .base_env import MultiAgentEnv, CommunicationEnv

logger = logging.getLogger(__name__)


class MathDebateEnv(MultiAgentEnv, CommunicationEnv):
    """
    数学辩论环境
    
    两个 Agent 通过辩论协作解决数学问题
    - Agent 0: 初始解答者
    - Agent 1: 评论者/反驳者
    
    通信稀疏化: 不是每个问题都需要多轮辩论
    """
    
    def __init__(
        self,
        dataset_path: str,
        max_samples: int = 1000,
        num_agents: int = 2,
        num_rounds: int = 2,
        communication_sparse: bool = True,
        sparse_threshold: float = 0.3
    ):
        """
        Args:
            dataset_path: MATH 数据集路径
            max_samples: 最大样本数
            num_agents: Agent 数量
            num_rounds: 最大辩论轮数
            communication_sparse: 是否启用通信稀疏化
            sparse_threshold: 通信阈值
        """
        self.dataset_path = dataset_path
        self.max_samples = max_samples
        self.num_agents = num_agents
        self.num_rounds = num_rounds
        self.communication_sparse = communication_sparse
        self.sparse_threshold = sparse_threshold
        
        # 加载数据
        self.data = self._load_data()
        
        # 环境状态
        self.current_idx = 0
        self.current_problem = None
        self.current_answer = None
        self.messages = {}  # agent_id -> list of messages
        
        logger.info(f"📚 MathDebateEnv 初始化完成: {len(self.data)} 条数据")
    
    def _load_data(self) -> List[Dict]:
        """加载 MATH 数据"""
        with open(self.dataset_path, 'r') as f:
            data = json.load(f)
        
        # 取前 max_samples 条
        data = data[:self.max_samples]
        
        # 预处理：提取最终答案
        processed = []
        for item in data:
            problem = item.get('prompt', item.get('problem', ''))
            solution = item.get('solution', '')
            answer = item.get('answer', '')
            
            final_answer = self._extract_final_answer(solution, answer)
            
            processed.append({
                'problem': problem,
                'solution': solution,
                'answer': answer,
                'final_answer': final_answer
            })
        
        return processed
    
    def _extract_final_answer(self, solution: str, answer: str = "") -> str:
        """从解答中提取最终数字答案"""
        # 优先用 answer 字段
        if answer:
            # 清理 \\boxed{} 等格式
            cleaned = self._clean_answer(answer)
            if cleaned:
                return cleaned
        
        # 从 solution 中提取
        # 匹配 \\boxed{...}
        boxed = re.search(r'\\boxed\{([^}]+)\}', solution)
        if boxed:
            return boxed.group(1).strip()
        
        # 匹配 $...$
        dollar = re.search(r'\$([^$]+)\$', solution)
        if dollar:
            return dollar.group(1).strip()
        
        # 取最后一个数字
        numbers = re.findall(r'-?\d+\.?\d*', solution)
        if numbers:
            return numbers[-1]
        
        # 取最后一行
        if solution:
            return solution.split('\n')[-1].strip()
        
        return ""
    
    def _clean_answer(self, answer: str) -> str:
        """清理答案格式"""
        # 去掉 \\boxed{}
        answer = re.sub(r'\\boxed\{([^}]+)\}', r'\1', answer)
        # 去掉 $...$
        answer = re.sub(r'\$([^$]+)\$', r'\1', answer)
        return answer.strip()
    
    def reset(self) -> List[Dict]:
        """重置环境，返回所有 Agent 的初始观察"""
        # 随机打乱数据
        random.shuffle(self.data)
        self.current_idx = 0
        
        return self._get_observations()
    
    def _get_observations(self) -> List[Dict]:
        """获取当前问题的观察"""
        item = self.data[self.current_idx]
        self.current_problem = item['problem']
        self.current_answer = item['final_answer']
        
        obs = {
            'problem': self.current_problem,
            'ground_truth': self.current_answer,
            'round': 0,
            'messages': [],
            'is_first_agent': True  # Agent 0 的初始观察
        }
        
        # 初始化消息队列
        self.messages = {0: [], 1: []}
        
        return [obs.copy() for _ in range(self.num_agents)]
    
    def step(self, actions: List[str]) -> Tuple[List[Dict], List[float], bool, Dict]:
        """
        执行 Agent 的动作
        
        Args:
            actions: [agent_0_response, agent_1_response] 每个 Agent 的回应
        
        Returns:
            observations: 更新后的观察
            rewards: 每个 Agent 的奖励
            done: 是否结束
            info: 附加信息
        """
        item = self.data[self.current_idx]
        ground_truth = item['final_answer']
        
        # 获取 Agent 0 的最终回答（用于评分）
        final_response = actions[0] if len(actions) > 0 else ""
        
        # 计算奖励
        reward = self._compute_reward(final_response, ground_truth)
        rewards = [reward for _ in range(self.num_agents)]
        
        # 移动到下一个样本
        self.current_idx += 1
        done = self.current_idx >= len(self.data)
        
        # 更新观察
        if not done:
            observations = self._get_observations()
        else:
            observations = [None for _ in range(self.num_agents)]
        
        info = {
            'problem': self.current_problem,
            'response': final_response,
            'ground_truth': ground_truth,
            'correct': reward > 0.5
        }
        
        return observations, rewards, done, info
    
    def _compute_reward(self, response: str, ground_truth: str) -> float:
        """
        计算回答的奖励
        
        奖励规则:
        - 精确匹配: 1.0
        - 数值匹配: 0.8
        - 部分匹配: 0.3
        - 其他: 0.0
        """
        response_clean = self._clean_answer(response)
        ground_truth_clean = self._clean_answer(ground_truth)
        
        # 精确匹配
        if response_clean == ground_truth_clean:
            return 1.0
        
        # 数值匹配
        response_nums = re.findall(r'-?\d+\.?\d*', response_clean)
        truth_nums = re.findall(r'-?\d+\.?\d*', ground_truth_clean)
        
        if response_nums and truth_nums:
            # 检查是否有共同数字
            for tn in truth_nums:
                if tn in response_nums:
                    return 0.8
        
        # 部分内容匹配
        response_lower = response_clean.lower()
        truth_lower = ground_truth_clean.lower()
        
        if truth_lower in response_lower:
            return 0.5
        
        # 有 \\boxed 或类似结构
        if 'boxed' in response_lower or len(response_nums) > 0:
            return 0.2
        
        return 0.0
    
    def get_num_agents(self) -> int:
        """获取 Agent 数量"""
        return self.num_agents
    
    def send_message(
        self,
        from_agent: int,
        to_agent: int,
        message: str
    ) -> None:
        """发送消息"""
        self.messages[to_agent].append({
            'from': from_agent,
            'content': message
        })
    
    def receive_message(self, agent_id: int) -> List[Dict]:
        """接收消息"""
        messages = self.messages[agent_id].copy()
        self.messages[agent_id] = []
        return messages
    
    def get_observation_with_messages(
        self,
        agent_id: int,
        raw_obs: Dict
    ) -> Dict:
        """获取包含消息的观察"""
        obs = raw_obs.copy()
        messages = self.receive_message(agent_id)
        obs['messages'] = messages
        obs['num_messages'] = len(messages)
        return obs
    
    def should_use_communication(self, problem: str) -> bool:
        """
        判断是否应该使用通信（基于启发式规则）
        
        简化版：问题长度超过阈值时启用通信
        未来可以替换为学习到的决策网络
        """
        if not self.communication_sparse:
            return True
        
        # 简单启发式：问题较长时启用通信
        return len(problem) > 100
    
    def build_debate_prompt(
        self,
        problem: str,
        agent_id: int,
        other_response: Optional[str] = None,
        round_num: int = 0
    ) -> str:
        """
        构建辩论 prompt
        
        Args:
            problem: 数学问题
            agent_id: 当前 Agent ID (0 或 1)
            other_response: 对手的回答（如果有）
            round_num: 当前轮数
        """
        if other_response is None:
            # 第一轮：初始回答
            return f"""请解决以下数学问题。给出你的解答步骤和最终答案。

问题: {problem}

你的解答："""
        else:
            # 后续轮次：评论对手的回答
            role = "Agent 0" if agent_id == 0 else "Agent 1"
            return f"""数学问题: {problem}

对方的回答: {other_response}

作为 {role}，请评价对方的回答，并给出你的不同见解或补充。如果对方回答正确，可以表示认同并补充；如果有错误，请指出并给出正确答案。

你的回应："""


class SingleAgentEnv:
    """
    单 Agent 环境（用于 Stage 1 学习）
    
    简化版：直接用问题-答案对训练单个 Agent
    不需要通信
    """
    
    def __init__(
        self,
        dataset_path: str,
        max_samples: int = 1000
    ):
        self.dataset_path = dataset_path
        self.max_samples = max_samples
        self.data = self._load_data()
        self.current_idx = 0
        
        logger.info(f"📚 SingleAgentEnv 初始化完成: {len(self.data)} 条数据")
    
    def _load_data(self) -> List[Dict]:
        """加载数据"""
        with open(self.dataset_path, 'r') as f:
            data = json.load(f)
        
        return data[:self.max_samples]
    
    def reset(self) -> Dict:
        """重置环境"""
        random.shuffle(self.data)
        self.current_idx = 0
        return self._get_observation()
    
    def _get_observation(self) -> Dict:
        """获取观察"""
        item = self.data[self.current_idx]
        return {
            'problem': item.get('prompt', item.get('problem', '')),
            'solution': item.get('solution', ''),
            'answer': item.get('answer', ''),
            'final_answer': self._extract_answer(item)
        }
    
    def _extract_answer(self, item: Dict) -> str:
        """提取最终答案"""
        answer = item.get('answer', '')
        if answer:
            return answer
        
        solution = item.get('solution', '')
        boxed = re.search(r'\\boxed\{([^}]+)\}', solution)
        if boxed:
            return boxed.group(1).strip()
        
        return solution.split('\n')[-1].strip() if solution else ""
    
    def step(self, response: str) -> Tuple[Dict, float, bool, Dict]:
        """执行动作"""
        obs = self._get_observation()
        reward = self._compute_reward(response, obs['final_answer'])
        
        self.current_idx += 1
        done = self.current_idx >= len(self.data)
        
        if not done:
            next_obs = self._get_observation()
        else:
            next_obs = None
        
        info = {
            'correct': reward > 0.5,
            'problem': obs['problem'],
            'response': response,
            'ground_truth': obs['final_answer']
        }
        
        return next_obs, reward, done, info
    
    def _compute_reward(self, response: str, ground_truth: str) -> float:
        """计算奖励"""
        response_clean = re.sub(r'\\boxed\{([^}]+)\}', r'\1', response).strip()
        truth_clean = re.sub(r'\\boxed\{([^}]+)\}', r'\1', ground_truth).strip()
        
        if response_clean == truth_clean:
            return 1.0
        
        resp_nums = re.findall(r'-?\d+\.?\d*', response_clean)
        truth_nums = re.findall(r'-?\d+\.?\d*', truth_clean)
        
        if resp_nums and truth_nums:
            for tn in truth_nums:
                if tn in resp_nums:
                    return 0.8
        
        if truth_clean.lower() in response_clean.lower():
            return 0.5
        
        return 0.0
    
    def __len__(self):
        return len(self.data)
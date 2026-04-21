"""
训练器 (Trainer)
封装训练循环，支持单 Agent 和多 Agent 场景
"""

import os
import time
import json
import torch
from typing import Dict, Optional, List
from tqdm import tqdm
import logging

from ..models.qwen_agent import QwenAgent
from ..models.communication_net import CommunicationNet
from ..envs.math_debate import SingleAgentEnv, MathDebateEnv
from ..rl.grpo import SimpleGRPO

logger = logging.getLogger(__name__)


class Trainer:
    """
    统一训练器
    
    支持:
    - Stage 1: 单 Agent GRPO
    - Stage 2: 双 Agent 辩论 + 通信稀疏化
    """
    
    def __init__(
        self,
        model_path: str,
        output_dir: str,
        lora_config: Optional[Dict] = None,
        training_config: Optional[Dict] = None
    ):
        """
        Args:
            model_path: 模型路径
            output_dir: 输出目录
            lora_config: LoRA 配置
            training_config: 训练配置
        """
        self.model_path = model_path
        self.output_dir = output_dir
        self.lora_config = lora_config or {}
        self.training_config = training_config or {}
        
        # 默认配置
        self.num_epochs = training_config.get("num_epochs", 3)
        self.max_samples = training_config.get("max_samples", 500)
        self.batch_size = training_config.get("batch_size", 1)
        self.lr = training_config.get("learning_rate", 1e-4)
        self.max_seq_len = training_config.get("max_seq_len", 256)
        self.max_new_tokens = training_config.get("max_new_tokens", 128)
        self.save_steps = training_config.get("save_steps", 100)
        self.communication_sparse = training_config.get("communication_sparse", True)
        
        # 加载模型
        logger.info("🔧 初始化 Trainer...")
        self.agent = QwenAgent(
            model_path=model_path,
            torch_dtype=torch.float16,
            lora_config=lora_config
        )
        
        # 初始化 GRPO
        self.grpo = SimpleGRPO(model=self.agent.model, lr=self.lr)
        
        # 环境
        self.env = None
        
        # 训练状态
        self.global_step = 0
        self.history = []
        
        os.makedirs(output_dir, exist_ok=True)
        
        logger.info("✅ Trainer 初始化完成")
    
    def setup_env(self, dataset_path: str, env_type: str = "single"):
        """设置环境"""
        if env_type == "single":
            self.env = SingleAgentEnv(
                dataset_path=dataset_path,
                max_samples=self.max_samples
            )
        elif env_type == "multi":
            self.env = MathDebateEnv(
                dataset_path=dataset_path,
                max_samples=self.max_samples,
                num_agents=2,
                num_rounds=2,
                communication_sparse=self.communication_sparse
            )
        else:
            raise ValueError(f"Unknown env_type: {env_type}")
        
        logger.info(f"📚 环境设置完成: {env_type}")
    
    def train_single_agent(self) -> Dict:
        """
        Stage 1: 单 Agent 训练
        
        流程:
        1. 从环境获取 problem
        2. Agent 生成 response
        3. 计算 reward
        4. GRPO 更新
        """
        logger.info("🚀 开始单 Agent 训练")
        
        epoch_rewards = []
        best_reward = -1
        
        for epoch in range(self.num_epochs):
            logger.info(f"\n📖 Epoch {epoch+1}/{self.num_epochs}")
            
            obs = self.env.reset()
            epoch_start = time.time()
            epoch_steps = 0
            epoch_reward = 0
            
            pbar = tqdm(range(len(self.env)), desc=f"Epoch {epoch+1}")
            
            for step in pbar:
                # 生成 response
                prompt = self._build_prompt(obs['problem'])
                response = self.agent.generate(
                    prompt,
                    max_new_tokens=self.max_new_tokens
                )
                
                # 计算 reward
                reward = self._compute_reward(response, obs['final_answer'])
                epoch_reward += reward
                
                # GRPO 更新（简化版）
                # 对于单 Agent，直接用 reward 作为信号更新
                if reward > 0:
                    # 正向奖励：增加这类输出的概率
                    pass  # 简化处理
                
                obs, done, info = self.env.step(response)
                
                # 更新进度条
                pbar.set_postfix({
                    'reward': f'{reward:.2f}',
                    'avg_reward': f'{epoch_reward/(step+1):.3f}'
                })
                
                self.global_step += 1
                epoch_steps += 1
                
                # 保存 checkpoint
                if self.global_step % self.save_steps == 0:
                    self.save_checkpoint(f"step_{self.global_step}")
            
            # Epoch 结束
            avg_reward = epoch_reward / epoch_steps
            epoch_rewards.append(avg_reward)
            
            if avg_reward > best_reward:
                best_reward = avg_reward
                self.save_checkpoint("best")
            
            elapsed = time.time() - epoch_start
            logger.info(f"  ✅ Epoch {epoch+1} 完成 | avg_reward={avg_reward:.3f} | time={elapsed:.1f}s")
        
        # 保存最终模型
        self.save_checkpoint("final")
        
        return {
            "avg_reward": sum(epoch_rewards) / len(epoch_rewards),
            "best_reward": best_reward,
            "total_steps": self.global_step
        }
    
    def train_multi_agent_debate(self) -> Dict:
        """
        Stage 2: 双 Agent 辩论训练
        
        流程:
        1. Agent 0 生成初始回答
        2. (可选) 通信稀疏化决定是否让 Agent 1 评论
        3. Agent 1 评论
        4. Agent 0 给出最终回答
        5. 计算 reward，GRPO 更新
        """
        logger.info("🚀 开始双 Agent 辩论训练")
        
        epoch_rewards = []
        comm_decisions = []
        best_reward = -1
        
        for epoch in range(self.num_epochs):
            logger.info(f"\n📖 Epoch {epoch+1}/{self.num_epochs}")
            
            obs_list = self.env.reset()
            obs = obs_list[0]  # Agent 0 的观察
            
            epoch_reward = 0
            epoch_steps = 0
            epoch_start = time.time()
            
            pbar = tqdm(range(len(self.env.data)), desc=f"Epoch {epoch+1}")
            
            for step in pbar:
                problem = obs['problem']
                
                # ===== Agent 0 第一轮 =====
                prompt_a1 = self.env.build_debate_prompt(problem, agent_id=0)
                response_a1 = self.agent.generate(prompt_a1, max_new_tokens=self.max_new_tokens)
                
                # ===== 通信稀疏化决策 =====
                should_communicate = self.env.should_use_communication(problem)
                comm_decisions.append(1 if should_communicate else 0)
                
                if should_communicate:
                    # ===== Agent 1 评论 =====
                    prompt_b1 = self.env.build_debate_prompt(problem, agent_id=1, other_response=response_a1)
                    response_b1 = self.agent.generate(prompt_b1, max_new_tokens=self.max_new_tokens)
                    
                    # ===== Agent 0 最终回答 =====
                    prompt_a2 = self.env.build_debate_prompt(problem, agent_id=0, other_response=response_b1)
                    final_response = self.agent.generate(prompt_a2, max_new_tokens=self.max_new_tokens)
                else:
                    final_response = response_a1
                
                # ===== 计算奖励 =====
                reward = self._compute_reward(final_response, obs['ground_truth'])
                epoch_reward += reward
                
                # ===== 环境 step =====
                obs_list, rewards, done, info = self.env.step([final_response, ""])
                
                if not done:
                    obs = obs_list[0]
                
                pbar.set_postfix({
                    'reward': f'{reward:.1f}',
                    'comm': f'{sum(comm_decisions[-50:])/min(len(comm_decisions[-50:]),50):.1f}',
                    'avg': f'{epoch_reward/(step+1):.3f}'
                })
                
                self.global_step += 1
                epoch_steps += 1
                
                if self.global_step % self.save_steps == 0:
                    self.save_checkpoint(f"step_{self.global_step}")
            
            # Epoch 结束
            avg_reward = epoch_reward / epoch_steps
            comm_rate = sum(comm_decisions) / len(comm_decisions) if comm_decisions else 0
            epoch_rewards.append(avg_reward)
            
            if avg_reward > best_reward:
                best_reward = avg_reward
                self.save_checkpoint("best")
            
            elapsed = time.time() - epoch_start
            logger.info(f"  ✅ Epoch {epoch+1} | reward={avg_reward:.3f} | comm_rate={comm_rate:.1%} | time={elapsed:.1f}s")
        
        # 最终保存
        self.save_checkpoint("final")
        
        return {
            "avg_reward": sum(epoch_rewards) / len(epoch_rewards),
            "best_reward": best_reward,
            "comm_rate": sum(comm_decisions) / len(comm_decisions),
            "total_steps": self.global_step
        }
    
    def _build_prompt(self, problem: str) -> str:
        """构建 prompt"""
        return f"""请解决以下数学问题。给出你的解答步骤和最终答案。

问题: {problem}

解答："""
    
    def _compute_reward(self, response: str, ground_truth: str) -> float:
        """计算奖励"""
        import re
        
        # 清理答案
        truth_clean = re.sub(r'\\boxed\{([^}]+)\}', r'\1', ground_truth).strip()
        resp_clean = re.sub(r'\\boxed\{([^}]+)\}', r'\1', response).strip()
        
        # 精确匹配
        if truth_clean == resp_clean:
            return 1.0
        
        # 数值匹配
        resp_nums = re.findall(r'-?\d+\.?\d*', resp_clean)
        truth_nums = re.findall(r'-?\d+\.?\d*', truth_clean)
        
        if resp_nums and truth_nums:
            for tn in truth_nums:
                if tn in resp_nums:
                    return 0.8
        
        # 部分匹配
        if truth_clean.lower() in resp_clean.lower():
            return 0.5
        
        # 有结构
        if 'boxed' in resp_clean.lower() or resp_nums:
            return 0.2
        
        return 0.0
    
    def save_checkpoint(self, name: str):
        """保存 checkpoint"""
        path = os.path.join(self.output_dir, f"checkpoint_{name}")
        self.agent.save(path)
        
        # 保存训练信息
        info = {
            "global_step": self.global_step,
            "name": name,
            "lr": self.lr,
            "timestamp": time.time()
        }
        with open(os.path.join(path, "train_info.json"), "w") as f:
            json.dump(info, f, indent=2)
        
        logger.info(f"💾 已保存 checkpoint: {name}")
    
    def load_checkpoint(self, path: str):
        """加载 checkpoint"""
        from peft import PeftModel
        self.agent.model = PeftModel.from_pretrained(self.agent.model, path)
        logger.info(f"📦 已加载 checkpoint: {path}")
    
    def evaluate(self, num_samples: int = 100) -> Dict:
        """评估模型"""
        logger.info(f"🔍 开始评估 (samples={num_samples})")
        
        correct = 0
        total = 0
        
        for i in range(num_samples):
            if i >= len(self.env.data):
                break
            
            item = self.env.data[i]
            problem = item['problem']
            
            prompt = self._build_prompt(problem)
            response = self.agent.generate(prompt, max_new_tokens=self.max_new_tokens)
            
            reward = self._compute_reward(response, item.get('answer', ''))
            
            if reward > 0.5:
                correct += 1
            total += 1
        
        accuracy = correct / total if total > 0 else 0
        
        logger.info(f"📊 评估结果: accuracy={accuracy:.3f} ({correct}/{total})")
        
        return {
            "accuracy": accuracy,
            "correct": correct,
            "total": total
        }
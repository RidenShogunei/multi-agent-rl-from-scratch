"""
Qwen Agent Model
封装 Qwen 模型作为 RL Agent
"""

import torch
import torch.nn as nn
from transformers import AutoModelForCausalLM, AutoTokenizer, AutoConfig
from peft import LoraConfig, get_peft_model
from typing import Optional, Dict, Any
import logging

logger = logging.getLogger(__name__)


class QwenAgent(nn.Module):
    """
    基于 Qwen 的 RL Agent
    
    功能:
    - 加载预训练模型 + LoRA
    - 生成响应
    - 计算 log prob（用于 RL）
    """
    
    def __init__(
        self,
        model_path: str,
        torch_dtype: torch.dtype = torch.float16,
        device: str = "cuda",
        lora_config: Optional[Dict] = None,
        lora_only: bool = True
    ):
        super().__init__()
        
        self.model_path = model_path
        self.device = device
        self.torch_dtype = torch_dtype
        
        # 加载 tokenizer
        logger.info(f"📦 加载 tokenizer from {model_path}")
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_path,
            trust_remote_code=True
        )
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        
        # 加载模型
        logger.info(f"📦 加载模型 from {model_path}")
        self.model = AutoModelForCausalLM.from_pretrained(
            model_path,
            torch_dtype=torch_dtype,
            device_map=device,
            trust_remote_code=True
        )
        
        # 配置 LoRA（如果提供）
        self.lora_config = None
        if lora_config:
            self._setup_lora(lora_config)
        
        # 冻结原始参数（如果使用 LoRA only）
        if lora_only and lora_config:
            for param in self.model.parameters():
                param.requires_grad = False
            self._unfreeze_lora()
        
        logger.info("✅ QwenAgent 初始化完成")
    
    def _setup_lora(self, config: Dict):
        """配置 LoRA"""
        lora_cfg = LoraConfig(
            r=config.get("r", 8),
            lora_alpha=config.get("alpha", 16),
            target_modules=config.get("target_modules", ["q_proj", "k_proj", "v_proj", "o_proj"]),
            lora_dropout=config.get("dropout", 0.1),
            bias="none",
            task_type="CAUSAL_LM"
        )
        self.model = get_peft_model(self.model, lora_cfg)
        self.lora_config = lora_cfg
        
        trainable = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        total = sum(p.numel() for p in self.model.parameters())
        logger.info(f"📊 LoRA trainable: {trainable:,} / {total:,} ({100*trainable/total:.2f}%)")
    
    def _unfreeze_lora(self):
        """解冻 LoRA 参数"""
        for name, param in self.model.named_parameters():
            if "lora" in name.lower():
                param.requires_grad = True
    
    def generate(
        self,
        prompt: str,
        max_new_tokens: int = 128,
        temperature: float = 0.7,
        top_p: float = 0.9,
        do_sample: bool = True
    ) -> str:
        """
        生成响应
        
        Args:
            prompt: 输入提示
            max_new_tokens: 最大生成 token 数
            temperature: 采样温度
            top_p: nucleus 采样参数
            do_sample: 是否采样
        
        Returns:
            生成的文本
        """
        inputs = self.tokenizer(
            prompt,
            return_tensors="pt",
            truncation=True,
            max_length=2048
        ).to(self.device)
        
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_p=top_p,
                do_sample=do_sample,
                pad_token_id=self.tokenizer.pad_token_id or self.tokenizer.eos_token_id
            )
        
        response = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
        
        # 去掉输入部分
        if prompt in response:
            response = response[len(prompt):].strip()
        
        return response
    
    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        labels: Optional[torch.Tensor] = None
    ) -> Dict[str, torch.Tensor]:
        """
        前向传播，返回 loss 和 log_probs
        
        用于 RL 训练时的 advantage 计算
        """
        outputs = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            labels=labels
        )
        
        return {
            "loss": outputs.loss,
            "logits": outputs.logits,
            "hidden_states": outputs.hidden_states
        }
    
    def get_log_probs(
        self,
        input_ids: torch.Tensor,
        action_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        计算给定 action 的 log_prob
        
        用于 policy gradient 计算
        """
        outputs = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            use_cache=False
        )
        
        logits = outputs.logits  # [batch, seq, vocab]
        
        # 计算 log probs
        log_probs = torch.log_softmax(logits, dim=-1)
        
        # 获取 action 对应的 log prob
        # action_ids: [batch, seq_len]
        action_log_probs = log_probs.gather(-1, action_ids.unsqueeze(-1)).squeeze(-1)
        
        return action_log_probs
    
    def print_trainable_parameters(self):
        """打印可训练参数信息"""
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        total = sum(p.numel() for p in self.parameters())
        logger.info(f"📊 可训练: {trainable:,} / {total:,} ({100*trainable/total:.2f}%)")
    
    def save(self, path: str):
        """保存 LoRA 权重"""
        self.model.save_pretrained(path)
        logger.info(f"💾 已保存到 {path}")
    
    @classmethod
    def from_pretrained(cls, path: str, lora_path: str = None, **kwargs):
        """从保存的权重加载"""
        agent = cls(model_path=path, **kwargs)
        if lora_path:
            from peft import PeftModel
            agent.model = PeftModel.from_pretrained(agent.model, lora_path)
        return agent
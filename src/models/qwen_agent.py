"""
Qwen agent wrapper used for RL fine-tuning.
"""

import logging
from typing import Dict, Optional

import torch
import torch.nn as nn
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

logger = logging.getLogger(__name__)


class QwenAgent(nn.Module):
    def __init__(
        self,
        model_path: str,
        torch_dtype: torch.dtype = torch.float16,
        device: str = "cuda",
        lora_config: Optional[Dict] = None,
        lora_only: bool = True,
        quantization_config: Optional[Dict] = None,
    ):
        super().__init__()

        self.model_path = model_path
        self.device = device
        self.torch_dtype = torch_dtype

        logger.info(f"Loading tokenizer from {model_path}")
        self.tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        hf_quantization_config = self._build_quantization_config(quantization_config)

        logger.info(f"Loading base model from {model_path}")
        self.model = AutoModelForCausalLM.from_pretrained(
            model_path,
            torch_dtype=None if hf_quantization_config else torch_dtype,
            low_cpu_mem_usage=True,
            device_map="auto" if "cuda" in str(device).lower() else device,
            quantization_config=hf_quantization_config,
            trust_remote_code=True,
        )

        self.lora_config = None
        if lora_config:
            if hf_quantization_config:
                self.model = prepare_model_for_kbit_training(self.model)
            self._setup_lora(lora_config)

        if lora_only and lora_config:
            for param in self.model.parameters():
                param.requires_grad = False
            self._unfreeze_lora()

        if hasattr(self.model, "config"):
            self.model.config.use_cache = False
        if hasattr(self.model, "enable_input_require_grads"):
            self.model.enable_input_require_grads()

        logger.info("QwenAgent initialized")

    def _build_quantization_config(self, config: Optional[Dict]):
        if not config:
            return None

        if not config.get("load_in_4bit", False):
            return None

        compute_dtype = config.get("bnb_4bit_compute_dtype", "float16")
        dtype_map = {
            "float16": torch.float16,
            "bfloat16": torch.bfloat16,
            "float32": torch.float32,
        }

        return BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type=config.get("bnb_4bit_quant_type", "nf4"),
            bnb_4bit_compute_dtype=dtype_map.get(compute_dtype, torch.float16),
            bnb_4bit_use_double_quant=config.get("bnb_4bit_use_double_quant", True),
        )

    def _setup_lora(self, config: Dict):
        lora_cfg = LoraConfig(
            r=config.get("r", 8),
            lora_alpha=config.get("alpha", 16),
            target_modules=config.get("target_modules", ["q_proj", "k_proj", "v_proj", "o_proj"]),
            lora_dropout=config.get("dropout", 0.1),
            bias="none",
            task_type="CAUSAL_LM",
        )
        self.model = get_peft_model(self.model, lora_cfg)
        self.lora_config = lora_cfg

        self.print_trainable_parameters()

    def _unfreeze_lora(self):
        for name, param in self.model.named_parameters():
            if "lora" in name.lower():
                param.requires_grad = True

    def generate(
        self,
        prompt: str,
        max_new_tokens: int = 128,
        temperature: float = 0.7,
        top_p: float = 0.9,
        do_sample: bool = True,
    ) -> str:
        model_device = self.model.device
        inputs = self.tokenizer(
            prompt,
            return_tensors="pt",
            truncation=True,
            max_length=2048,
        ).to(model_device)

        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_p=top_p,
                do_sample=do_sample,
                use_cache=True,
                pad_token_id=self.tokenizer.pad_token_id or self.tokenizer.eos_token_id,
            )

        response = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
        if prompt in response:
            response = response[len(prompt) :].strip()

        return response

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        labels: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        outputs = self.model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)

        return {
            "loss": outputs.loss,
            "logits": outputs.logits,
            "hidden_states": outputs.hidden_states,
        }

    def get_log_probs(
        self,
        input_ids: torch.Tensor,
        action_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        outputs = self.model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
        logits = outputs.logits
        log_probs = torch.log_softmax(logits, dim=-1)
        action_log_probs = log_probs.gather(-1, action_ids.unsqueeze(-1)).squeeze(-1)
        return action_log_probs

    def print_trainable_parameters(self):
        trainable = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        total = sum(p.numel() for p in self.model.parameters())
        ratio = 100 * trainable / max(1, total)
        logger.info(f"Trainable params: {trainable:,} / {total:,} ({ratio:.2f}%)")

    def save(self, path: str):
        self.model.save_pretrained(path)
        logger.info(f"Saved checkpoint to {path}")

    @classmethod
    def from_pretrained(cls, path: str, lora_path: Optional[str] = None, **kwargs):
        agent = cls(model_path=path, **kwargs)
        if lora_path:
            from peft import PeftModel

            agent.model = PeftModel.from_pretrained(agent.model, lora_path)
        return agent

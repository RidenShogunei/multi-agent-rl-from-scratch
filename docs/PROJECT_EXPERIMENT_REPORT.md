# Multi-Agent RL From Scratch: Project and Experiment Report

Date: 2026-04-22

## 1. Project Overview

This repository explores multi-agent reinforcement learning for mathematical reasoning with small language models. The current system focuses on Qwen2.5-0.5B agents trained with LoRA/QLoRA under a limited 8GB GPU budget.

The project began as a teaching-oriented implementation of:

- single-agent RL for math problem solving
- two-agent debate, where one agent solves and another critiques
- sparse or structured communication between agents
- GRPO-style policy updates for language-model responses

The current version has been extended into a working two-agent QLoRA prototype:

- Agent 0 is a solver.
- Agent 1 is a critic.
- Each agent owns an independent Qwen2.5-0.5B 4-bit base model and independent LoRA adapter.
- Each agent has its own optimizer and checkpoint directory.
- The system can train and evaluate on an RTX 4060 Laptop GPU with 8GB VRAM.

## 2. Hardware and Environment

Validated environment:

- GPU: NVIDIA GeForce RTX 4060 Laptop GPU, 8GB VRAM
- Runtime: WSL Ubuntu-22.04
- Model: `/home/chenj/models/Qwen2.5-0.5B`
- Main dataset: `/home/chenj/workspace/MARTI/data/MATH/train.json`

Important setup fix:

The original WSL environment used a PyTorch CUDA build that did not match the driver stack. It was changed to a CUDA 12.6 PyTorch build:

```bash
python3 -m pip install --force-reinstall --no-cache-dir torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu126
python3 -m pip install bitsandbytes
```

After this change, CUDA became available from PyTorch and QLoRA ran normally.

## 3. Key Implementation Changes

### 3.1 Real RL Update Path

The earlier training loop mostly generated responses and computed rewards. The current version performs actual gradient updates:

- tokenize `prompt + response`
- mask prompt tokens
- compute response-token log probabilities
- apply reward-weighted policy-gradient loss
- update only trainable LoRA parameters

Main files:

- `src/rl/grpo.py`
- `src/training/trainer.py`

### 3.2 QLoRA Support

`QwenAgent` now supports optional 4-bit loading through `BitsAndBytesConfig`:

- `load_in_4bit=True`
- `bnb_4bit_quant_type="nf4"`
- `bnb_4bit_compute_dtype=torch.float16`
- `bnb_4bit_use_double_quant=True`

Main file:

- `src/models/qwen_agent.py`

### 3.3 Independent Two-Agent QLoRA Trainer

A new trainer was added for true two-policy training:

- Agent 0: independent Qwen0.5B 4-bit + LoRA
- Agent 1: independent Qwen0.5B 4-bit + LoRA
- separate optimizers
- separate checkpoints
- team reward based on Agent 0's revised final answer

Main files:

- `src/training/two_agent_qlora_trainer.py`
- `scripts/train_two_agent_qlora.py`

## 4. Training Runs

### 4.1 Two-Agent QLoRA Viability Check

Command:

```bash
python3 scripts/check_two_qwen_qlora.py --max_new_tokens 8 --max_seq_len 128
```

Observed GPU memory:

| Stage | Free VRAM |
|---|---:|
| start | 6.93GB |
| after agent0 load | 5.96GB |
| after agent1 load | 5.27GB |
| after agent0 update | 5.13GB |
| after agent1 update | 5.05GB |

Conclusion:

Two independent Qwen0.5B 4-bit + LoRA agents can load, generate, backpropagate, and update on the 8GB GPU.

### 4.2 Small Real Two-Agent RL Run

Config:

- `configs/two_agent_qlora_8gb_50.yaml`

Command:

```bash
python3 scripts/train_two_agent_qlora.py --config configs/two_agent_qlora_8gb_50.yaml
```

Training setup:

- 50 MATH training samples
- 1 epoch
- `max_new_tokens=32`
- `max_seq_len=160`
- gradient accumulation: 4

Result:

| Metric | Value |
|---|---:|
| Average reward | 0.206 |
| Best reward | 0.206 |
| Total steps | 50 |
| Runtime | about 6m 11s |

Checkpoint:

- `outputs/two_agent_qlora_8gb_50/two_agent_qlora/checkpoint_final`

Note:

`outputs/` is ignored by git, so checkpoints are not committed.

## 5. Benchmarking

Benchmark script:

- `scripts/benchmark_two_agent.py`

Supported benchmark names:

- `gsm8k`
- `math`
- `amc`
- `aime`
- direct JSON / JSONL paths

Supported modes:

- `base`: original Qwen0.5B, one generation
- `base_budget`: original Qwen0.5B, one generation with 3x token budget
- `agent0`: trained solver LoRA, one generation
- `agent0_budget`: trained solver LoRA, one generation with 3x token budget
- `two_agent`: Agent 0 answer, Agent 1 critique, Agent 0 revision
- `all`: run all modes

### 5.1 Strict Final-Answer Scoring

The first benchmark version used a loose score: if the correct number appeared anywhere in the response, it could receive credit. This overestimated performance.

The evaluator now uses stricter final-answer parsing:

- `#### answer`
- `Final Answer: answer`
- boxed LaTeX answers
- final numeric answer

Only the extracted final answer is scored.

## 6. Benchmark Results

All strict runs used:

- `max_new_tokens=64`
- budget modes used `192`
- checkpoint: `outputs/two_agent_qlora_8gb_50/two_agent_qlora/checkpoint_final`

### 6.1 GSM8K, seed 0, 30 samples

| Mode | Accuracy | Correct | Avg reward |
|---|---:|---:|---:|
| base | 0.000 | 0/30 | 0.000 |
| base_budget | 0.067 | 2/30 | 0.067 |
| agent0 | 0.033 | 1/30 | 0.033 |
| agent0_budget | 0.100 | 3/30 | 0.100 |
| two_agent | 0.000 | 0/30 | 0.000 |

Result file:

- `benchmark_gsm8k_strict_all_30_seed0.json`

### 6.2 MATH, seed 0, 30 samples

| Mode | Accuracy | Correct | Avg reward |
|---|---:|---:|---:|
| base | 0.067 | 2/30 | 0.067 |
| base_budget | 0.100 | 3/30 | 0.100 |
| agent0 | 0.033 | 1/30 | 0.033 |
| agent0_budget | 0.067 | 2/30 | 0.067 |
| two_agent | 0.033 | 1/30 | 0.033 |

Result file:

- `benchmark_math_strict_all_30_seed0.json`

### 6.3 GSM8K, seed 1, 20 samples

| Mode | Accuracy | Correct | Avg reward |
|---|---:|---:|---:|
| base | 0.050 | 1/20 | 0.050 |
| base_budget | 0.050 | 1/20 | 0.050 |
| agent0 | 0.000 | 0/20 | 0.000 |
| agent0_budget | 0.200 | 4/20 | 0.200 |
| two_agent | 0.050 | 1/20 | 0.050 |

Result file:

- `benchmark_gsm8k_strict_all_20_seed1.json`

## 7. Interpretation

The system can now run true two-agent QLoRA RL on the 8GB GPU. That is the main engineering milestone.

However, the current two-agent policy is not yet better than a single model given an equivalent token budget under strict final-answer evaluation.

The strongest mode in the strict runs is usually:

- `agent0_budget`

This suggests that the current critic/revision loop spends additional tokens but does not yet reliably improve the final answer. Agent 1 often produces generic critique instead of a concrete corrected answer.

The earlier loose GSM8K result showed `two_agent=26%` on 50 samples, but this was not reliable because the scoring rule was too permissive. Strict scoring gives a more honest result.

## 8. Current Conclusion

This version establishes:

- working single-agent RL updates
- working 4-bit QLoRA model loading
- working two independent Qwen0.5B agents on 8GB VRAM
- working two-agent RL training
- working GSM8K/MATH benchmark evaluation
- evidence that the current debate protocol needs improvement before scaling training

Current research conclusion:

Two-agent QLoRA is feasible on the hardware, but the current critic/revision protocol is not yet effective enough to beat single-agent equal-budget decoding.

## 9. Recommended Next Steps

1. Enforce answer format.

Every generation should end with:

```text
Final Answer: <answer>
```

2. Make Agent 1 structured.

Agent 1 should output:

```text
Verdict: correct|incorrect
Error: ...
Corrected Answer: ...
```

3. Train Agent 1 with critique-quality reward.

Reward Agent 1 when Agent 0's revised answer improves over Agent 0's initial answer.

4. Track initial-vs-revised metrics.

Benchmark should report:

- initial correct
- revised correct
- improved
- regressed

5. Re-run larger benchmark.

After prompt/reward fixes, run:

```bash
python3 scripts/benchmark_two_agent.py --benchmark gsm8k --mode all --samples 100 --max_new_tokens 64 --shuffle --seed 0
python3 scripts/benchmark_two_agent.py --benchmark math --mode all --samples 100 --max_new_tokens 64 --shuffle --seed 0
```


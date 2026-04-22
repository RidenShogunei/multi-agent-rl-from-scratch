# Multi-Agent RL from Scratch

A beginner-friendly project for learning multi-agent reinforcement learning through practice.

## Current Experiment Report

The current version includes a working two-agent QLoRA RL prototype for 8GB GPUs, plus GSM8K/MATH benchmark results.

See: [Project and Experiment Report](docs/PROJECT_EXPERIMENT_REPORT.md)

## 🎯 Project Goals

1. **Understand** multi-agent RL fundamentals from scratch
2. **Implement** core algorithms (GRPO, advantage estimation)
3. **Build** a communication-sparse mechanism for agent debate
4. **Train & Evaluate** on MATH dataset with Qwen models

## 📚 Learning Path

| Stage | Topic | Description |
|-------|-------|-------------|
| 1 | Single Agent RL | Basic GRPO training loop |
| 2 | Dual Agent Communication | Agent debate mechanism |
| 3 | Communication Sparse | Learn when to communicate |
| 4 | Full Training | Complete training + evaluation |

## 🛠️ Quick Start

```bash
# Install
pip install -e .

# Train (single agent)
python scripts/train.py --config configs/default.yaml

# Evaluate
python scripts/eval.py --checkpoint outputs/final
```

## 📦 Requirements

- Python 3.11+
- PyTorch 2.5+
- Transformers 4.57+
- PEFT (LoRA)
- 8GB+ GPU (tested on RTX 4060)

## 📁 Project Structure

```
multi-agent-rl-from-scratch/
├── configs/          # Configuration files
├── src/              # Core source code
│   ├── models/       # Agent models & communication
│   ├── envs/         # Environment definitions
│   ├── rl/           # RL algorithms
│   └── training/     # Training logic
├── scripts/          # Executable scripts
├── notebooks/        # Jupyter tutorials
└── tests/            # Unit tests
```

## 📄 License

MIT License

## 🙏 Acknowledgments

Inspired by [MARTI](https://github.com/THUDM/MARTI) from Tsinghua.

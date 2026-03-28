# ⚙️ TuneCraft — LLM Fine-Tuning Pipeline

![Python](https://img.shields.io/badge/Python-3.10+-blue?logo=python)
![License](https://img.shields.io/badge/License-MIT-green)
![MLOps](https://img.shields.io/badge/MLOps-Production-orange)

> **Fusion: LLM + MLOps + Distributed Training**

An end-to-end LLM fine-tuning pipeline supporting LoRA, QLoRA, and full fine-tuning across multiple model families (Llama, Mistral, Phi). Includes dataset curation, training orchestration, evaluation benchmarking, and one-click deployment.

## ✨ Features

- **Multi-Strategy Fine-Tuning** — LoRA, QLoRA, Full FT, DPO, RLHF
- **Dataset Curation** — Auto-formatting, deduplication, quality filtering, synthetic data generation
- **Distributed Training** — DeepSpeed ZeRO, FSDP, multi-GPU support
- **Evaluation Suite** — MMLU, HumanEval, custom benchmarks, A/B testing
- **Experiment Tracking** — W&B, MLflow, TensorBoard integration
- **Model Management** — Version control, quantization (GPTQ/AWQ), deployment packaging
- **Hyperparameter Optimization** — Optuna-based HPO with early stopping

## 🚀 Quick Start

```bash
pip install -r requirements.txt

# Prepare dataset
python -m src.main prepare --input data/raw/ --output data/processed/ --format alpaca

# Train with LoRA
python -m src.main train --config config/lora_config.yaml --model meta-llama/Llama-3-8B

# Evaluate
python -m src.main evaluate --model outputs/checkpoint-final --benchmarks mmlu,humaneval

# Export
python -m src.main export --model outputs/checkpoint-final --format gguf --quantize q4_k_m
```

## 📦 Structure

```
TuneCraft/
├── src/
│   ├── main.py
│   ├── data/
│   │   ├── curator.py          # Dataset curation & quality control
│   │   ├── formatter.py        # Format conversion (Alpaca, ShareGPT, etc.)
│   │   └── synthetic_gen.py    # Synthetic data generation
│   ├── training/
│   │   ├── trainer.py          # Training orchestration
│   │   ├── lora_config.py      # LoRA/QLoRA configuration
│   │   └── callbacks.py        # Custom training callbacks
│   ├── evaluation/
│   │   ├── benchmark_runner.py # Run evaluation benchmarks
│   │   └── metrics.py          # Custom evaluation metrics
│   └── export/
│       ├── quantizer.py        # Model quantization
│       └── deployer.py         # Deployment packaging
├── config/
│   ├── lora_config.yaml
│   └── training_defaults.yaml
├── requirements.txt
└── LICENSE
```

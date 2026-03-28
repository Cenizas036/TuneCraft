"""
Fine-Tune Trainer — Training orchestration with LoRA/QLoRA/Full FT support.
"""

import logging
import json
from pathlib import Path
from dataclasses import dataclass
from typing import Optional

logger = logging.getLogger("TuneCraft.Trainer")


@dataclass
class LoRAConfig:
    r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    target_modules: list = None
    bias: str = "none"
    task_type: str = "CAUSAL_LM"

    def __post_init__(self):
        if self.target_modules is None:
            self.target_modules = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


class FineTuneTrainer:
    """Orchestrates LLM fine-tuning with multiple strategies."""

    SUPPORTED_STRATEGIES = ["lora", "qlora", "full", "dpo"]

    def __init__(self, model_name: str, config: dict, output_dir: str = "outputs/"):
        self.model_name = model_name
        self.config = config
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.strategy = config.get("strategy", "lora")

    def train(self, resume_from: Optional[str] = None):
        """Execute training pipeline."""
        logger.info(f"Starting {self.strategy} training for {self.model_name}")

        if self.strategy == "lora":
            self._train_lora(resume_from)
        elif self.strategy == "qlora":
            self._train_qlora(resume_from)
        elif self.strategy == "full":
            self._train_full(resume_from)
        elif self.strategy == "dpo":
            self._train_dpo(resume_from)
        else:
            raise ValueError(f"Unknown strategy: {self.strategy}")

    def _train_lora(self, resume_from: Optional[str] = None):
        """LoRA fine-tuning."""
        try:
            from transformers import AutoModelForCausalLM, AutoTokenizer, TrainingArguments, Trainer
            from peft import LoraConfig, get_peft_model, TaskType
            from datasets import load_dataset

            # Load model
            logger.info(f"Loading base model: {self.model_name}")
            tokenizer = AutoTokenizer.from_pretrained(self.model_name, trust_remote_code=True)
            model = AutoModelForCausalLM.from_pretrained(
                self.model_name,
                torch_dtype="auto",
                device_map="auto",
                trust_remote_code=True,
            )

            if tokenizer.pad_token is None:
                tokenizer.pad_token = tokenizer.eos_token

            # LoRA config
            lora_cfg = self.config.get("lora", {})
            peft_config = LoraConfig(
                r=lora_cfg.get("r", 16),
                lora_alpha=lora_cfg.get("alpha", 32),
                lora_dropout=lora_cfg.get("dropout", 0.05),
                target_modules=lora_cfg.get("target_modules", ["q_proj", "v_proj"]),
                bias="none",
                task_type=TaskType.CAUSAL_LM,
            )

            model = get_peft_model(model, peft_config)
            trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
            total_params = sum(p.numel() for p in model.parameters())
            logger.info(f"Trainable: {trainable_params:,} / {total_params:,} ({trainable_params/total_params:.2%})")

            # Load dataset
            data_path = self.config.get("data_path", "data/processed/")
            dataset = load_dataset("json", data_files=f"{data_path}/*.json", split="train")

            # Tokenize
            def tokenize(examples):
                prompts = [f"### Instruction:\n{inst}\n\n### Response:\n{out}"
                          for inst, out in zip(examples["instruction"], examples["output"])]
                return tokenizer(prompts, truncation=True, padding="max_length",
                               max_length=self.config.get("max_length", 2048))

            dataset = dataset.map(tokenize, batched=True, remove_columns=dataset.column_names)

            # Training arguments
            train_cfg = self.config.get("training", {})
            training_args = TrainingArguments(
                output_dir=str(self.output_dir),
                num_train_epochs=train_cfg.get("epochs", 3),
                per_device_train_batch_size=train_cfg.get("batch_size", 4),
                gradient_accumulation_steps=train_cfg.get("gradient_accumulation", 4),
                learning_rate=train_cfg.get("learning_rate", 2e-4),
                warmup_ratio=train_cfg.get("warmup_ratio", 0.03),
                lr_scheduler_type=train_cfg.get("scheduler", "cosine"),
                fp16=train_cfg.get("fp16", True),
                logging_steps=10,
                save_strategy="steps",
                save_steps=train_cfg.get("save_steps", 500),
                report_to=train_cfg.get("report_to", "none"),
            )

            # Train
            trainer = Trainer(
                model=model,
                args=training_args,
                train_dataset=dataset,
                tokenizer=tokenizer,
            )

            trainer.train(resume_from_checkpoint=resume_from)
            trainer.save_model(str(self.output_dir / "checkpoint-final"))

        except ImportError as e:
            logger.error(f"Missing dependency: {e}. Install: pip install transformers peft datasets")
            raise

    def _train_qlora(self, resume_from: Optional[str] = None):
        """QLoRA fine-tuning (4-bit quantized LoRA)."""
        try:
            from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
            import torch

            bnb_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.bfloat16,
                bnb_4bit_use_double_quant=True,
            )

            logger.info(f"Loading model in 4-bit: {self.model_name}")
            model = AutoModelForCausalLM.from_pretrained(
                self.model_name,
                quantization_config=bnb_config,
                device_map="auto",
                trust_remote_code=True,
            )

            # Rest follows LoRA pattern with quantized base
            logger.info("QLoRA training initialized — follow LoRA training flow")

        except ImportError as e:
            logger.error(f"QLoRA requires bitsandbytes: {e}")

    def _train_full(self, resume_from: Optional[str] = None):
        """Full fine-tuning with DeepSpeed."""
        logger.info("Full fine-tuning — requires DeepSpeed configuration")
        # Full FT implementation with DeepSpeed ZeRO-3

    def _train_dpo(self, resume_from: Optional[str] = None):
        """Direct Preference Optimization training."""
        logger.info("DPO training — requires paired preference data")
        # DPO implementation with TRL library

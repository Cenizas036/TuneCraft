"""
Benchmark Runner — Evaluation suite for fine-tuned models.
"""

import logging
import json
from pathlib import Path

logger = logging.getLogger("TuneCraft.Benchmark")


class BenchmarkRunner:
    """Runs evaluation benchmarks against fine-tuned models."""

    AVAILABLE_BENCHMARKS = {
        "mmlu": "Massive Multitask Language Understanding",
        "humaneval": "Code generation (HumanEval)",
        "gsm8k": "Grade School Math",
        "hellaswag": "Commonsense Reasoning",
        "truthfulqa": "Truthfulness evaluation",
        "winogrande": "Coreference resolution",
        "arc": "AI2 Reasoning Challenge",
        "custom": "Custom task-specific benchmarks",
    }

    def __init__(self, model_path: str):
        self.model_path = model_path
        self.model = None
        self.tokenizer = None

    def load_model(self):
        """Load the model for evaluation."""
        try:
            from transformers import AutoModelForCausalLM, AutoTokenizer
            self.tokenizer = AutoTokenizer.from_pretrained(self.model_path)
            self.model = AutoModelForCausalLM.from_pretrained(
                self.model_path, torch_dtype="auto", device_map="auto"
            )
            logger.info(f"Loaded model from {self.model_path}")
        except Exception as e:
            logger.error(f"Model loading failed: {e}")

    def run(self, benchmarks: list[str]) -> dict:
        """Run specified benchmarks."""
        self.load_model()
        results = {}

        for benchmark in benchmarks:
            if benchmark in self.AVAILABLE_BENCHMARKS:
                logger.info(f"Running benchmark: {benchmark}")
                score = self._run_benchmark(benchmark)
                results[benchmark] = score
            else:
                logger.warning(f"Unknown benchmark: {benchmark}")

        return results

    def _run_benchmark(self, benchmark: str) -> float:
        """Run a single benchmark."""
        runners = {
            "mmlu": self._run_mmlu,
            "humaneval": self._run_humaneval,
            "gsm8k": self._run_gsm8k,
            "hellaswag": self._run_hellaswag,
        }

        runner = runners.get(benchmark, self._run_generic)
        return runner()

    def _run_mmlu(self) -> float:
        """MMLU benchmark — multi-choice QA across 57 subjects."""
        try:
            from datasets import load_dataset
            dataset = load_dataset("cais/mmlu", "all", split="test[:100]")
            correct = 0
            total = 0

            for sample in dataset:
                question = sample["question"]
                choices = sample["choices"]
                answer = sample["answer"]

                prompt = f"Question: {question}\n"
                for i, choice in enumerate(choices):
                    prompt += f"{chr(65+i)}. {choice}\n"
                prompt += "\nAnswer:"

                prediction = self._predict(prompt, max_tokens=5)
                predicted_idx = ord(prediction.strip()[0].upper()) - 65 if prediction.strip() else -1

                if predicted_idx == answer:
                    correct += 1
                total += 1

            return correct / max(total, 1)
        except Exception as e:
            logger.error(f"MMLU failed: {e}")
            return 0.0

    def _run_humaneval(self) -> float:
        """HumanEval code generation benchmark."""
        logger.info("HumanEval — requires code execution sandbox")
        return 0.0

    def _run_gsm8k(self) -> float:
        """GSM8K math reasoning benchmark."""
        logger.info("GSM8K — math reasoning evaluation")
        return 0.0

    def _run_hellaswag(self) -> float:
        """HellaSwag commonsense reasoning."""
        logger.info("HellaSwag — commonsense reasoning")
        return 0.0

    def _run_generic(self) -> float:
        """Generic benchmark runner."""
        return 0.0

    def _predict(self, prompt: str, max_tokens: int = 100) -> str:
        """Generate a prediction from the model."""
        if not self.model or not self.tokenizer:
            return ""
        try:
            inputs = self.tokenizer(prompt, return_tensors="pt").to(self.model.device)
            outputs = self.model.generate(**inputs, max_new_tokens=max_tokens, do_sample=False)
            return self.tokenizer.decode(outputs[0][inputs.input_ids.shape[1]:], skip_special_tokens=True)
        except Exception as e:
            logger.error(f"Prediction failed: {e}")
            return ""

"""
TuneCraft — LLM Fine-Tuning Pipeline
Main CLI entry point.
"""

import click
import yaml
from pathlib import Path


@click.group()
def cli():
    """TuneCraft — End-to-end LLM Fine-Tuning Pipeline"""
    pass


@cli.command()
@click.option("--input", "input_dir", required=True, help="Raw data directory")
@click.option("--output", "output_dir", required=True, help="Processed data output")
@click.option("--format", "fmt", type=click.Choice(["alpaca", "sharegpt", "conversation", "instruct"]), default="alpaca")
@click.option("--quality-filter", is_flag=True, default=True)
@click.option("--dedup", is_flag=True, default=True)
@click.option("--max-samples", default=None, type=int)
def prepare(input_dir, output_dir, fmt, quality_filter, dedup, max_samples):
    """Prepare and curate training dataset."""
    from .data.curator import DataCurator
    from .data.formatter import DataFormatter

    curator = DataCurator()
    formatter = DataFormatter(target_format=fmt)

    click.echo(f"📊 Loading data from {input_dir}")
    raw_data = curator.load_directory(input_dir)
    click.echo(f"   Loaded {len(raw_data)} samples")

    if quality_filter:
        raw_data = curator.quality_filter(raw_data)
        click.echo(f"   After quality filter: {len(raw_data)} samples")

    if dedup:
        raw_data = curator.deduplicate(raw_data)
        click.echo(f"   After deduplication: {len(raw_data)} samples")

    if max_samples:
        raw_data = raw_data[:max_samples]

    formatted = formatter.format(raw_data)
    formatter.save(formatted, output_dir)
    click.echo(f"✅ Saved {len(formatted)} samples to {output_dir}")


@cli.command()
@click.option("--config", "-c", required=True, help="Training config YAML")
@click.option("--model", "-m", required=True, help="Base model name/path")
@click.option("--output-dir", "-o", default="outputs/", help="Output directory")
@click.option("--resume", default=None, help="Resume from checkpoint")
def train(config, model, output_dir, resume):
    """Fine-tune an LLM with the specified configuration."""
    from .training.trainer import FineTuneTrainer

    with open(config) as f:
        train_config = yaml.safe_load(f)

    trainer = FineTuneTrainer(
        model_name=model,
        config=train_config,
        output_dir=output_dir,
    )

    click.echo(f"🚀 Starting fine-tuning of {model}")
    click.echo(f"   Strategy: {train_config.get('strategy', 'lora')}")
    click.echo(f"   Output: {output_dir}")

    trainer.train(resume_from=resume)
    click.echo("✅ Training complete!")


@cli.command()
@click.option("--model", "-m", required=True, help="Model checkpoint path")
@click.option("--benchmarks", "-b", default="mmlu", help="Comma-separated benchmark names")
@click.option("--output", "-o", default=None, help="Results output file")
def evaluate(model, benchmarks, output):
    """Evaluate a fine-tuned model against benchmarks."""
    from .evaluation.benchmark_runner import BenchmarkRunner

    benchmark_list = benchmarks.split(",")
    runner = BenchmarkRunner(model_path=model)

    click.echo(f"📊 Evaluating {model} on: {', '.join(benchmark_list)}")
    results = runner.run(benchmark_list)

    for name, score in results.items():
        click.echo(f"   {name}: {score:.2%}")

    if output:
        import json
        Path(output).write_text(json.dumps(results, indent=2))


@cli.command()
@click.option("--model", "-m", required=True)
@click.option("--format", "fmt", type=click.Choice(["gguf", "safetensors", "onnx"]), default="gguf")
@click.option("--quantize", "-q", default=None, help="Quantization (q4_k_m, q8_0, etc.)")
def export(model, fmt, quantize):
    """Export and optionally quantize the fine-tuned model."""
    from .export.quantizer import ModelQuantizer

    quantizer = ModelQuantizer()
    click.echo(f"📦 Exporting {model} as {fmt}")

    if quantize:
        click.echo(f"   Quantization: {quantize}")
        quantizer.quantize(model, fmt, quantize)
    else:
        quantizer.export(model, fmt)

    click.echo("✅ Export complete!")


if __name__ == "__main__":
    cli()

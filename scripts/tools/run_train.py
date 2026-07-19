"""CLI entry point for small GPT training experiments."""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


CONFIG_SECTIONS = {
    "data": {"artifact_name", "processed_dir"},
    "output": {"out_root", "run_name"},
    "model": {"block_size", "n_layer", "n_head", "n_embd", "dropout", "bias"},
    "train": {
        "max_iters",
        "eval_interval",
        "eval_iters",
        "save_interval",
        "max_checkpoints",
        "log_interval",
        "batch_size",
        "learning_rate",
        "weight_decay",
        "beta1",
        "beta2",
        "grad_clip",
        "device",
        "dtype",
    },
}


DEFAULT_TRAIN_CONFIG = {
    "data": {
        "artifact_name": None,
        "processed_dir": None,
    },
    "output": {
        "out_root": None,
        "run_name": None,
    },
    "model": {
        "block_size": 64,
        "n_layer": 2,
        "n_head": 2,
        "n_embd": 64,
        "dropout": 0.0,
        "bias": True,
    },
    "train": {
        "max_iters": 2,
        "eval_interval": 1,
        "eval_iters": 2,
        "save_interval": 1,
        "max_checkpoints": 3,
        "log_interval": 1,
        "batch_size": 2,
        "learning_rate": 1e-3,
        "weight_decay": 0.1,
        "beta1": 0.9,
        "beta2": 0.95,
        "grad_clip": 1.0,
        "device": "cpu",
        "dtype": "bfloat16",
    },
}


def build_arg_parser() -> argparse.ArgumentParser:
    """Create the CLI parser for selecting a YAML training config."""
    parser = argparse.ArgumentParser(description="Train a small GPT from a YAML config.")
    parser.add_argument("--config", required=True, help="Path to a YAML training config.")
    parser.add_argument("--project-root", default=str(PROJECT_ROOT))
    return parser


def _default_config() -> dict:
    """Return a fresh nested default config dictionary."""
    return {
        section: values.copy()
        for section, values in DEFAULT_TRAIN_CONFIG.items()
    }


def _flatten_config(raw_config: dict) -> dict:
    """Validate nested YAML sections and flatten them to argparse-style keys."""
    flattened = {}
    for section, values in raw_config.items():
        if section not in CONFIG_SECTIONS:
            raise ValueError(f"Unknown config section: {section}")
        if values is None:
            continue
        if not isinstance(values, dict):
            raise ValueError(f"Config section must be a mapping: {section}")
        unknown_keys = set(values) - CONFIG_SECTIONS[section]
        if unknown_keys:
            unknown = ", ".join(sorted(unknown_keys))
            raise ValueError(f"Unknown config keys in {section}: {unknown}")
        flattened.update(values)
    return flattened


def load_train_config(config_path: str | Path, project_root: str | Path | None = None) -> argparse.Namespace:
    """Load a YAML training config and merge it with parser defaults."""
    path = Path(config_path)
    if not path.is_file():
        raise FileNotFoundError(f"Training config does not exist: {path}")

    loaded = yaml.safe_load(path.read_text(encoding="utf-8"))
    if loaded is None:
        loaded = {}
    if not isinstance(loaded, dict):
        raise ValueError(f"Training config must be a YAML mapping: {path}")

    merged = _default_config()
    for section, values in loaded.items():
        if section not in CONFIG_SECTIONS:
            raise ValueError(f"Unknown config section: {section}")
        if values is None:
            continue
        if not isinstance(values, dict):
            raise ValueError(f"Config section must be a mapping: {section}")
        unknown_keys = set(values) - CONFIG_SECTIONS[section]
        if unknown_keys:
            unknown = ", ".join(sorted(unknown_keys))
            raise ValueError(f"Unknown config keys in {section}: {unknown}")
        merged[section].update(values)

    args = argparse.Namespace(
        config=str(path),
        project_root=str(project_root) if project_root is not None else str(PROJECT_ROOT),
        **_flatten_config(merged),
    )
    return args


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments, expanding --config YAML values when provided."""
    parser = build_arg_parser()
    parsed = parser.parse_args(argv)
    return load_train_config(parsed.config, project_root=parsed.project_root)


def resolve_processed_dir(args: argparse.Namespace) -> Path:
    """Resolve the processed token artifact directory from parsed arguments."""
    if args.processed_dir is not None:
        return Path(args.processed_dir)
    if args.artifact_name is None:
        raise ValueError("Either --artifact-name or --processed-dir is required")
    return Path(args.project_root) / "data" / "processed" / args.artifact_name


def resolve_run_name(args: argparse.Namespace) -> str:
    """Resolve a stable output run name from explicit args or artifact names."""
    if args.run_name is not None:
        return args.run_name
    if args.artifact_name is not None:
        return f"{args.artifact_name}_smoke"
    return f"{Path(args.processed_dir).name}_smoke"


def resolve_out_dir(args: argparse.Namespace) -> Path:
    """Resolve the checkpoint and metadata output directory for the run."""
    out_root = Path(args.out_root) if args.out_root is not None else Path(args.project_root) / "outputs" / "train"
    return out_root / resolve_run_name(args)


def copy_config_to_out_dir(config_path: str | Path, out_dir: str | Path) -> Path:
    """Copy the source YAML config into the run output directory."""
    source = Path(config_path)
    if not source.is_file():
        raise FileNotFoundError(f"Training config does not exist: {source}")
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    destination = out_path / "train_config.yaml"
    shutil.copyfile(source, destination)
    return destination


def main(argv: list[str] | None = None) -> Path:
    """Build batcher, model, optimizer, and train loop from CLI or YAML config."""
    from scripts.dataset import RandomTokenWindowBatcher
    from scripts.model import GPT, GPTConfig
    from scripts.tools.train_loop import TrainLoopConfig, run_training

    args = parse_args(argv)
    processed_dir = resolve_processed_dir(args)
    out_dir = resolve_out_dir(args)
    copy_config_to_out_dir(args.config, out_dir)

    batcher = RandomTokenWindowBatcher(
        processed_dir=processed_dir,
        block_size=args.block_size,
        batch_size=args.batch_size,
        device=args.device,
    )
    model_config = GPTConfig(
        vocab_size=batcher.vocab_size,
        block_size=args.block_size,
        n_layer=args.n_layer,
        n_head=args.n_head,
        n_embd=args.n_embd,
        dropout=args.dropout,
        bias=args.bias,
    )
    model = GPT(model_config).to(args.device)
    optimizer = model.configure_optimizers(
        weight_decay=args.weight_decay,
        learning_rate=args.learning_rate,
        betas=(args.beta1, args.beta2),
        device_type="cuda" if "cuda" in args.device else "cpu",
    )
    train_config = TrainLoopConfig(
        out_dir=out_dir,
        max_iters=args.max_iters,
        eval_interval=args.eval_interval,
        eval_iters=args.eval_iters,
        save_interval=args.save_interval,
        max_checkpoints=args.max_checkpoints,
        log_interval=args.log_interval,
        grad_clip=args.grad_clip,
        dtype=args.dtype,
    )
    print(
        f"[Run] artifact={batcher.artifact_name} processed_dir={processed_dir} "
        f"out_dir={out_dir} vocab_size={batcher.vocab_size}"
    )
    return run_training(model, optimizer, batcher, train_config)


if __name__ == "__main__":
    main()

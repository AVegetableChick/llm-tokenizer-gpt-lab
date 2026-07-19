"""Small training loop utilities for tokenizer-to-GPT experiments."""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass
from contextlib import nullcontext
from pathlib import Path
from typing import Any, Protocol

import torch

from scripts.dataset import RandomTokenWindowBatcher
from scripts.loss import causal_lm_loss


@dataclass(frozen=True)
class TrainLoopConfig:
    """Hyperparameters and artifact settings controlled by the training YAML."""

    out_dir: Path
    max_iters: int = 2
    eval_interval: int = 1
    eval_iters: int = 2
    save_interval: int = 1
    max_checkpoints: int = 3
    log_interval: int = 1
    grad_clip: float = 1.0
    dtype: str = "bfloat16"

    def __post_init__(self) -> None:
        """Validate loop intervals before training starts."""
        if self.max_iters < 1:
            raise ValueError("max_iters must be >= 1")
        if self.eval_interval < 1:
            raise ValueError("eval_interval must be >= 1")
        if self.save_interval < 1:
            raise ValueError("save_interval must be >= 1")
        if self.max_checkpoints < 1:
            raise ValueError("max_checkpoints must be >= 1")
        if self.log_interval < 1:
            raise ValueError("log_interval must be >= 1")


TORCH_DTYPES = {
    "float32": torch.float32,
    "bfloat16": torch.bfloat16,
    "float16": torch.float16,
}


class SummaryWriterLike(Protocol):
    """Minimal scalar writer interface used by the training loop."""

    def add_scalar(self, tag: str, scalar_value: float, global_step: int) -> None:
        """Record one scalar value."""

    def close(self) -> None:
        """Flush and close the writer."""


def autocast_context(device_type: str, dtype: str):
    """Return the configured autocast context or a no-op context for float32."""
    if dtype not in TORCH_DTYPES:
        raise ValueError(f"Unsupported dtype: {dtype}")
    if dtype == "float32":
        return nullcontext()
    return torch.autocast(device_type=device_type, dtype=TORCH_DTYPES[dtype])


def create_summary_writer(out_dir: str | Path) -> SummaryWriterLike:
    """Create a TensorBoard SummaryWriter under the run output directory."""
    from torch.utils.tensorboard import SummaryWriter

    log_dir = Path(out_dir) / "tensorboard"
    return SummaryWriter(log_dir=str(log_dir))


def _jsonable_config(config: TrainLoopConfig) -> dict[str, Any]:
    """Convert TrainLoopConfig to JSON-safe metadata for run artifacts."""
    payload = asdict(config)
    payload["out_dir"] = str(payload["out_dir"])
    return payload


def train_step(
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    x: torch.Tensor,
    y: torch.Tensor,
    grad_clip: float = 1.0,
    dtype: str = "bfloat16",
) -> float:
    """Run one forward/backward/update step and return the scalar loss."""
    model.train()
    optimizer.zero_grad(set_to_none=True)
    with autocast_context(x.device.type, dtype):
        logits = model(x)
        loss = causal_lm_loss(logits, y)
    loss.backward()
    if grad_clip != 0.0:
        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
    optimizer.step()
    return float(loss.item())


@torch.no_grad()
def estimate_eval_loss(
    model: torch.nn.Module,
    batcher: RandomTokenWindowBatcher,
    eval_iters: int,
    dtype: str = "bfloat16",
) -> dict[str, float]:
    """Estimate train and validation loss with a small number (eval_iters) of batches."""
    model.eval()
    losses: dict[str, float] = {}
    for split in ("train", "val"):
        values = []
        for _ in range(eval_iters):
            x, y = batcher.get_batch(split)
            with autocast_context(x.device.type, dtype):
                logits = model(x)
                values.append(float(causal_lm_loss(logits, y).item()))
        losses[split] = sum(values) / len(values)
    model.train()
    return losses


def save_checkpoint(
    out_dir: str | Path,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    config: TrainLoopConfig,
    dataset_meta: dict[str, Any],
    iter_num: int,
    best_val_loss: float,
) -> Path:
    """Save a compact checkpoint and return its path."""
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    ckpt_path = out_path / f"ckpt_iter_{iter_num:06d}.pt"
    checkpoint = {
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "model_args": asdict(model.config),
        "train_config": _jsonable_config(config),
        "dataset_meta": dataset_meta,
        "iter_num": iter_num,
        "best_val_loss": best_val_loss,
    }
    torch.save(checkpoint, ckpt_path)
    return ckpt_path


def _checkpoint_iter(checkpoint_path: Path) -> int:
    """Return the iteration number encoded in a numbered checkpoint path."""
    return int(checkpoint_path.stem.rsplit("_", maxsplit=1)[-1])


def prune_old_checkpoints(out_dir: str | Path, max_checkpoints: int) -> None:
    """Keep only the newest numbered checkpoints in the output directory."""
    out_path = Path(out_dir)
    checkpoints = sorted(out_path.glob("ckpt_iter_*.pt"), key=_checkpoint_iter)
    for checkpoint_path in checkpoints[:-max_checkpoints]:
        checkpoint_path.unlink()


def write_run_metadata(
    out_dir: str | Path,
    config: TrainLoopConfig,
    dataset_meta: dict[str, Any],
) -> None:
    """Persist readable run metadata next to checkpoint artifacts."""
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    (out_path / "train_config.json").write_text(
        json.dumps(_jsonable_config(config), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (out_path / "run_meta.json").write_text(
        json.dumps(
            {
                "created_at_unix": time.time(),
                "dataset_meta": dataset_meta,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )


def run_training(
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    batcher: RandomTokenWindowBatcher,
    config: TrainLoopConfig,
    summary_writer: SummaryWriterLike | None = None,
) -> Path:
    """Run a small training loop and save the latest checkpoint."""
    write_run_metadata(config.out_dir, config, batcher.meta)
    writer = summary_writer if summary_writer is not None else create_summary_writer(config.out_dir)
    best_val_loss = float("inf")
    last_ckpt = Path(config.out_dir) / f"ckpt_iter_{config.max_iters:06d}.pt"

    try:
        for iter_num in range(1, config.max_iters + 1):
            # 1. --- train step ---
            x, y = batcher.get_batch("train")
            loss = train_step(model, optimizer, x, y, grad_clip=config.grad_clip, dtype=config.dtype)
            writer.add_scalar("train/loss", loss, iter_num)
            if iter_num % config.log_interval == 0:
                print(f"[Train] iter={iter_num} loss={loss:.4f}")

            # 2. --- eval step ---
            if iter_num % config.eval_interval == 0:
                losses = estimate_eval_loss(model, batcher, config.eval_iters, dtype=config.dtype)
                best_val_loss = min(best_val_loss, losses["val"])
                writer.add_scalar("eval/train_loss", losses["train"], iter_num)
                writer.add_scalar("eval/val_loss", losses["val"], iter_num)
                print(
                    f"[Eval] iter={iter_num} "
                    f"train_loss={losses['train']:.4f} val_loss={losses['val']:.4f}"
                )

            # 3. --- checkpoint step ---
            if iter_num % config.save_interval == 0 or iter_num == config.max_iters:
                last_ckpt = save_checkpoint(
                    out_dir=config.out_dir,
                    model=model,
                    optimizer=optimizer,
                    config=config,
                    dataset_meta=batcher.meta,
                    iter_num=iter_num,
                    best_val_loss=best_val_loss,
                )
                prune_old_checkpoints(config.out_dir, config.max_checkpoints)
                print(f"[Save] checkpoint={last_ckpt}")
    finally:
        writer.close()
    return last_ckpt

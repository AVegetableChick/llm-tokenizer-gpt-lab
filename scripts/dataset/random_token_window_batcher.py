"""Random token-window batcher for preprocessed language-model artifacts."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import torch


SUPPORTED_DTYPES = {
    "uint16": np.dtype(np.uint16),
    "uint32": np.dtype(np.uint32),
}


def load_meta(processed_dir: str | Path) -> dict[str, Any]:
    """Load the human-readable metadata saved by data_preprocess.py."""
    meta_path = Path(processed_dir) / "meta.json"
    if not meta_path.is_file():
        raise FileNotFoundError(f"Missing dataset metadata: {meta_path}")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    for key in ("vocab_size", "dtype"):
        if key not in meta:
            raise ValueError(f"meta.json missing required field: {key}")
    if meta["dtype"] not in SUPPORTED_DTYPES:
        raise ValueError(f"Unsupported token dtype in meta.json: {meta['dtype']}")
    return meta


def build_shifted_batch(
    data: np.ndarray,
    starts: torch.Tensor,
    block_size: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build x/y tensors where y is x shifted one token to the right."""
    x = torch.stack(
        [
            torch.from_numpy(data[int(i) : int(i) + block_size].astype(np.int64))
            for i in starts
        ]
    )
    y = torch.stack(
        [
            torch.from_numpy(data[int(i) + 1 : int(i) + 1 + block_size].astype(np.int64))
            for i in starts
        ]
    )
    return x, y


class RandomTokenWindowBatcher:
    """Sample random fixed-length token windows from train/val token streams.

    This is not a torch Dataset: it has no stable item index, length, or epoch
    semantics. It returns complete shifted language-model batches via
    get_batch().
    """

    def __init__(
        self,
        processed_dir: str | Path,
        block_size: int,
        batch_size: int,
        device: str = "cpu",
    ) -> None:
        """Open processed train/val token binaries and validate batch settings."""
        self.processed_dir = Path(processed_dir)
        self.block_size = block_size
        self.batch_size = batch_size
        self.device = device
        self.device_type = "cuda" if "cuda" in device else "cpu"
        self.meta = load_meta(self.processed_dir)
        self.dtype = SUPPORTED_DTYPES[self.meta["dtype"]]
        self.artifact_name = self.meta.get("artifact_name", self.processed_dir.name)
        self.vocab_size = int(self.meta["vocab_size"])

        self.train_path = self.processed_dir / "train.bin"
        self.val_path = self.processed_dir / "val.bin"
        if not self.train_path.is_file():
            raise FileNotFoundError(f"Missing training tokens: {self.train_path}")
        if not self.val_path.is_file():
            raise FileNotFoundError(f"Missing validation tokens: {self.val_path}")

        self.train_data = np.memmap(self.train_path, dtype=self.dtype, mode="r")
        self.val_data = np.memmap(self.val_path, dtype=self.dtype, mode="r")
        self._validate_split_size("train", self.train_data)
        self._validate_split_size("val", self.val_data)

    def _validate_split_size(self, split: str, data: np.ndarray) -> None:
        """Ensure a split has enough tokens to produce shifted training batches."""
        if len(data) <= self.block_size:
            raise ValueError(
                f"{split}.bin must contain more than block_size tokens: "
                f"tokens={len(data)}, block_size={self.block_size}"
            )

    def get_batch(self, split: str) -> tuple[torch.Tensor, torch.Tensor]:
        """Sample a random shifted batch from the requested split on the target device."""
        if split == "train":
            data = self.train_data
        elif split == "val":
            data = self.val_data
        else:
            raise ValueError(f"Unsupported split: {split}")

        starts = torch.randint(len(data) - self.block_size, (self.batch_size,))
        x, y = build_shifted_batch(data, starts, self.block_size)
        if self.device_type == "cuda":
            x = x.pin_memory().to(self.device, non_blocking=True)
            y = y.pin_memory().to(self.device, non_blocking=True)
        else:
            x = x.to(self.device)
            y = y.to(self.device)
        return x, y

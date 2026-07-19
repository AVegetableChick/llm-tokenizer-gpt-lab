"""Common tokenizer interface for the lab experiments.

This base class is intentionally algorithm-neutral. It does not assume bytes,
BPE merges, regex splitting, or any specific vocabulary representation.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path


class BaseTokenizer(ABC):
    """Abstract interface shared by all experiment tokenizers."""

    tokenizer_type = "base"

    @abstractmethod
    def train(self, text: str) -> None:
        """Fit tokenizer state from raw text."""
        raise NotImplementedError

    @abstractmethod
    def encode(self, text: str) -> list[int]:
        """Convert text into token ids."""
        raise NotImplementedError

    @abstractmethod
    def decode(self, ids: list[int]) -> str:
        """Convert token ids back into text."""
        raise NotImplementedError

    @property
    @abstractmethod
    def vocab_size(self) -> int:
        """Return the number of tokens available to the model."""
        raise NotImplementedError

    @abstractmethod
    def save(self, output_dir: str | Path) -> None:
        """Persist tokenizer artifacts.

        Subclasses should override this when they have trainable state.
        """
        raise NotImplementedError(f"{self.__class__.__name__} does not implement save().")

    @classmethod
    @abstractmethod
    def load(cls, input_dir: str | Path):
        """Load tokenizer artifacts from disk."""
        raise NotImplementedError(f"{cls.__name__} does not implement load().")

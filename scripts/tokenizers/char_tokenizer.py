"""Character-level tokenizer for small language-modeling experiments."""

from __future__ import annotations

import json
from pathlib import Path

from .base import BaseTokenizer


class CharTokenizer(BaseTokenizer):
    """Tokenizer that maps each character to one token id.

    The tokenizer keeps only two lookup tables: `char2id` and `id2char`.
    `[UNK]` handles unseen characters. `[EOS]` is reserved for future document
    boundaries, but `encode()` does not insert it automatically.
    """

    tokenizer_type = "char"
    unk_token = "[UNK]"
    eos_token = "[EOS]"

    def __init__(self):
        """Initialize the reserved special-token vocabulary."""
        self.char2id: dict[str, int] = {
            self.unk_token: 0,
            self.eos_token: 1,
        }
        self.id2char: dict[int, str] = {
            0: self.unk_token,
            1: self.eos_token,
        }

    def encode(self, text: str) -> list[int]:
        """Encode text into character token ids.

        Characters not seen during training are mapped to `[UNK]`. EOS is not
        appended here because document boundaries should be handled by the data
        preparation step, not by plain text encoding.
        """
        return [self.char2id.get(ch, self.char2id[self.unk_token]) for ch in text]

    def decode(self, ids: list[int]) -> str:
        """Decode token ids back into text.

        If the model outputs a special token id, the decoded text contains the
        literal marker because the original character cannot be recovered.
        """
        chars = []
        for idx in ids:
            if idx not in self.id2char:
                raise ValueError(f"Unknown token id: {idx}")
            chars.append(self.id2char[idx])
        return "".join(chars)

    def train(self, text: str) -> None:
        """Build the vocabulary from raw text.

        The current dataset is a single document, so this tokenizer reserves
        EOS but does not add it to encoded samples yet. Characters are assigned
        ids in first-seen order after the reserved special tokens.
        """
        for ch in text:
            if ch not in self.char2id:
                idx = len(self.char2id)
                self.char2id[ch] = idx
                self.id2char[idx] = ch

    def save(self, output_dir: str | Path) -> None:
        """Save the trained character vocabulary as JSON."""
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        payload = {
            "tokenizer_type": self.tokenizer_type,
            "unk_token": self.unk_token,
            "eos_token": self.eos_token,
            "char2id": self.char2id,
        }
        (output_path / "tokenizer.json").write_text(
            json.dumps(payload, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    @classmethod
    def load(cls, input_dir: str | Path):
        """Load a character tokenizer from a saved JSON artifact."""
        input_path = Path(input_dir)
        payload = json.loads((input_path / "tokenizer.json").read_text(encoding="utf-8"))
        tokenizer = cls()
        tokenizer.char2id = {ch: int(idx) for ch, idx in payload["char2id"].items()}
        tokenizer.id2char = {idx: ch for ch, idx in tokenizer.char2id.items()}
        return tokenizer

    @property
    def vocab_size(self) -> int:
        """Return the current number of character and special tokens."""
        return len(self.char2id)

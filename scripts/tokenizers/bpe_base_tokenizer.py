"""Byte-level BPE tokenizer implementation for the lab experiments."""

from __future__ import annotations

import json
from pathlib import Path

from .base import BaseTokenizer


class BPEBaseTokenizer(BaseTokenizer):
    """Base class for byte-level BPE tokenizer implementations.

    Raw text is first converted to UTF-8 bytes. Training repeatedly merges the
    most frequent adjacent bytestring pair and records the learned merge order.
    Encoding reuses that learned order, but should not scan the full merge list
    on every input. Instead, each encode iteration should collect adjacent pairs
    from the current token sequence and use `merge_pair2rank` to choose the
    mergeable pair with the smallest rank.

    Persistent tokenizer state:
    - `bytestring2id`: maps base or merged bytestring tokens to token ids.
    - `id2bytestring`: maps token ids back to bytestring tokens for decoding.
    - `merge_rank`: ordered list of learned merge pairs. The list index is the
      rank, so earlier entries have higher merge priority.
    - `special_tokens`: maps reserved text markers such as `[EOS]` to token ids.
      Byte-level BPE does not need `[UNK]` because all UTF-8 bytes are covered
      by the base vocabulary. `[EOS]` is reserved for document boundaries, but
      `encode()` does not insert it automatically.

    Runtime-derived state:
    - `merge_pair2rank`: maps `(left_bytestring, right_bytestring)` to merge
      rank for fast encode-time priority lookup. This can be rebuilt from
      `merge_rank` after loading a tokenizer.

    Training hyperparameters:
    - `vocab_size`: target vocabulary size, including 256 raw byte tokens and
      the reserved special tokens. Internally, `max_merge_num` is derived as
      `vocab_size - 256 - len(special_tokens)`.
    - `priority_rule`: deterministic tie-break rule when multiple adjacent
      pairs have the same frequency during training. `FIRST_APPEAR` is the
      default rule.
    """

    tokenizer_type = "bpe"
    eos_token = "[EOS]"
    base_vocab_size = 256
    supported_priority_rules = {"FIRST_APPEAR"}

    def __init__(self, vocab_size: int, priority_rule: str = "FIRST_APPEAR"):
        """Initialize byte vocabulary, special tokens, and merge settings."""
        self.special_tokens: dict[str, int] = {
            self.eos_token: 0,
        }
        self.inverse_special_tokens = {idx: token for token, idx in self.special_tokens.items()}
        self.special_token_count = len(self.special_tokens)
        min_vocab_size = self.base_vocab_size + self.special_token_count
        assert vocab_size >= min_vocab_size, f"vocab_size must be at least {min_vocab_size}"
        if priority_rule not in self.supported_priority_rules:
            raise ValueError(f"Unsupported priority_rule: {priority_rule}")

        self.target_vocab_size = vocab_size
        self.priority_rule = priority_rule
        self.max_merge_num = vocab_size - min_vocab_size
        self.merge_rank: list[tuple[bytes, bytes]] = []
        self.merge_pair2rank: dict[tuple[bytes, bytes], int] = {}
        self._initialize_byte_vocab()

    @property
    def vocab_size(self) -> int:
        """Return the target vocabulary size configured for training."""
        return self.target_vocab_size

    def _initialize_byte_vocab(self) -> None:
        """Create the fixed 256 UTF-8 byte vocabulary after reserved ids."""
        self.bytestring2id: dict[bytes, int] = {
            bytes([byte_id]): byte_id + self.special_token_count
            for byte_id in range(self.base_vocab_size)
        }
        self.id2bytestring: dict[int, bytes] = {
            token_id: bytestring
            for bytestring, token_id in self.bytestring2id.items()
        }

    def _reset_training_state(self) -> None:
        """Clear learned merges while keeping the tokenizer configuration."""
        self.merge_rank = []
        self.merge_pair2rank = {}
        self._initialize_byte_vocab()

    @staticmethod
    def _text_to_bytes(text: str) -> list[bytes]:
        """Convert text into one-bytes using UTF-8."""
        return [bytes([byte_id]) for byte_id in text.encode("utf-8")]

    @staticmethod
    def _collect_pair_stats(tokens: list[bytes]) -> dict[tuple[bytes, bytes], tuple[int, int]]:
        """Return dict with {pair: (count, first_seen_index)}."""
        stats: dict[tuple[bytes, bytes], tuple[int, int]] = {}
        for index, pair in enumerate(zip(tokens, tokens[1:])):
            if pair in stats:
                count, first_seen = stats[pair]
                stats[pair] = (count + 1, first_seen)
            else:
                stats[pair] = (1, index)
        return stats

    def _select_training_pair(self, tokens: list[bytes]) -> tuple[bytes, bytes] | None:
        """Choose the next pair to merge according to frequency and tie-break rule."""
        stats = self._collect_pair_stats(tokens)
        if not stats:
            return None
        if self.priority_rule == "FIRST_APPEAR":
            return min(stats, key=lambda pair: (-stats[pair][0], stats[pair][1]))
        raise ValueError(f"Unsupported priority_rule: {self.priority_rule}")

    @staticmethod
    def _merge_pair(tokens: list[bytes], pair: tuple[bytes, bytes]) -> list[bytes]:
        """Apply one non-overlapping pair merge to a token sequence."""
        merged = pair[0] + pair[1]
        new_tokens: list[bytes] = []
        index = 0
        while index < len(tokens):
            if index < len(tokens) - 1 and tokens[index] == pair[0] and tokens[index + 1] == pair[1]:
                new_tokens.append(merged)
                index += 2  # critical to ensure non-overlapping pair merge
            else:
                new_tokens.append(tokens[index])
                index += 1
        return new_tokens

    def _add_merge_to_tokenizer(self, pair: tuple[bytes, bytes]) -> None:
        """Register a learned merge pair and assign its new token id."""
        merged = pair[0] + pair[1]
        token_id = self.special_token_count + self.base_vocab_size + len(self.merge_rank)
        self.merge_pair2rank[pair] = len(self.merge_rank)
        self.merge_rank.append(pair)
        self.bytestring2id[merged] = token_id
        self.id2bytestring[token_id] = merged

    def train(self, text: str) -> None:
        """Build BPE merge rules from raw text.
        
        Two conditions to end the training procedure:
        - reach max_merge_num.
        - len(tokens) == 1 that have no pairs left.
        """
        self._reset_training_state()
        tokens = self._text_to_bytes(text)
        for rank in range(self.max_merge_num):
            pair = self._select_training_pair(tokens)
            if pair is None:
                break
            self._add_merge_to_tokenizer(pair)
            tokens = self._merge_pair(tokens, pair)

            print(f"[Training] Rank {rank}, merge pair ({pair[0]}, {pair[1]}) as token {len(self.bytestring2id)+self.special_token_count}")
            
            if len(tokens) < 2:
                break

    def _find_best_encode_pair(self, tokens: list[bytes]) -> tuple[bytes, bytes] | None:
        """Find the mergeable adjacent pair with the smallest learned rank."""
        best_pair = None
        best_rank = float("inf")
        for pair in zip(tokens, tokens[1:]):
            rank = self.merge_pair2rank.get(pair)
            if rank is not None and rank < best_rank:
                best_pair = pair
                best_rank = rank
        return best_pair
    
    def encode(self, text: str) -> list[int]:
        """Encode text into token ids using learned BPE merge ranks."""
        tokens = self._text_to_bytes(text)
        round = 0
        while len(tokens) >= 2:
            best_pair = self._find_best_encode_pair(tokens)
            if best_pair is None:
                break
            tokens = self._merge_pair(tokens, best_pair)
            round += 1
            print(f"[Encode] Round {round}, merge pair ({best_pair[0]}, {best_pair[1]}) as token {self.bytestring2id[best_pair[0] + best_pair[1]]}")
        return [self.bytestring2id[token] for token in tokens]

    def decode(self, ids: list[int]) -> str:
        """Decode token ids back into text.

        Special tokens are rendered as readable markers such as `[EOS]`. This
        is useful for inspection, but those markers are not raw text bytes.
        """
        parts: list[bytes] = []
        for idx in ids:
            if idx in self.id2bytestring:
                parts.append(self.id2bytestring[idx])
            elif idx in self.inverse_special_tokens:
                parts.append(self.inverse_special_tokens[idx].encode("utf-8"))
            else:
                raise ValueError(f"Unknown token id: {idx}")
        return b"".join(parts).decode("utf-8", errors="replace")

    @staticmethod
    def _bytes_to_hex(value: bytes) -> str:
        """Encode arbitrary bytes as JSON-safe hexadecimal text."""
        return value.hex()

    @staticmethod
    def _hex_to_bytes(value: str) -> bytes:
        """Decode a hexadecimal JSON key back into raw bytes."""
        return bytes.fromhex(value)

    def save(self, output_dir: str | Path) -> None:
        """Save learned BPE state and byte vocabulary as JSON."""
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        payload = {
            "tokenizer_type": self.tokenizer_type,
            "vocab_size": self.target_vocab_size,
            "priority_rule": self.priority_rule,
            "special_tokens": self.special_tokens,
            "bytestring2id": {
                self._bytes_to_hex(bytestring): token_id
                for bytestring, token_id in self.bytestring2id.items()
            },
            "merge_rank": [
                [self._bytes_to_hex(left), self._bytes_to_hex(right)]
                for left, right in self.merge_rank
            ],
        }
        (output_path / "tokenizer.json").write_text(
            json.dumps(payload, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    @classmethod
    def load(cls, input_dir: str | Path):
        """Load a byte-level BPE tokenizer and rebuild runtime indexes."""
        input_path = Path(input_dir)
        payload = json.loads((input_path / "tokenizer.json").read_text(encoding="utf-8"))
        tokenizer = cls(
            vocab_size=int(payload["vocab_size"]),
            priority_rule=payload.get("priority_rule", "FIRST_APPEAR"),
        )
        tokenizer.special_tokens = {token: int(idx) for token, idx in payload["special_tokens"].items()}
        tokenizer.inverse_special_tokens = {idx: token for token, idx in tokenizer.special_tokens.items()}
        tokenizer.special_token_count = len(tokenizer.special_tokens)
        tokenizer.bytestring2id = {
            cls._hex_to_bytes(bytestring_hex): int(token_id)
            for bytestring_hex, token_id in payload["bytestring2id"].items()
        }
        tokenizer.id2bytestring = {
            token_id: bytestring
            for bytestring, token_id in tokenizer.bytestring2id.items()
        }
        tokenizer.merge_rank = [
            (cls._hex_to_bytes(left), cls._hex_to_bytes(right))
            for left, right in payload["merge_rank"]
        ]
        tokenizer.merge_pair2rank = {
            pair: rank
            for rank, pair in enumerate(tokenizer.merge_rank)
        }
        return tokenizer

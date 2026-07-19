"""Train a tokenizer on train text and encode train/val splits.

This script assumes the raw train/validation split has already been created.
The tokenizer is trained only on the training text to avoid validation leakage.
Tokenizer artifacts and processed arrays are saved separately by tokenizer name:

- trained_tokenizers/<A>
- data/processed/<A>
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.tokenizers import BPEBaseTokenizer, BaseTokenizer, CharTokenizer


@dataclass(frozen=True)
class PreprocessResult:
    processed_dir: Path
    tokenizer_dir: Path
    train_bin_path: Path
    val_bin_path: Path
    meta_path: Path
    train_tokens: int
    val_tokens: int
    vocab_size: int
    dtype: str
    tokenizer_name: str
    artifact_name: str


def build_tokenizer(tokenizer_name: str, vocab_size: int | None = None) -> BaseTokenizer:
    """Create a tokenizer by name and tokenizer-specific options."""
    normalized_name = tokenizer_name.lower()
    if normalized_name == "char":
        return CharTokenizer()
    if normalized_name == "bpe":
        if vocab_size is None:
            raise ValueError("vocab_size is required for bpe tokenizer")
        return BPEBaseTokenizer(vocab_size=vocab_size)
    raise ValueError(f"Unsupported tokenizer: {tokenizer_name}")


def choose_token_dtype(vocab_size: int, dtype: str = "auto") -> np.dtype:
    """Choose a compact integer dtype for token ids."""
    if dtype == "auto":
        return np.dtype(np.uint16 if vocab_size <= np.iinfo(np.uint16).max else np.uint32)
    if dtype == "uint16":
        if vocab_size > np.iinfo(np.uint16).max:
            raise ValueError("uint16 cannot store this tokenizer vocab_size")
        return np.dtype(np.uint16)
    if dtype == "uint32":
        return np.dtype(np.uint32)
    raise ValueError(f"Unsupported dtype: {dtype}")


def write_token_ids(ids: list[int], output_path: Path, dtype: np.dtype) -> None:
    """Write token ids as a flat binary array."""
    np.asarray(ids, dtype=dtype).tofile(output_path)


def resolve_artifact_name(tokenizer_name: str, artifact_name: str | None = None) -> str:
    """Return the directory name used for tokenizer and processed data."""
    name = artifact_name if artifact_name is not None else tokenizer_name
    name = name.strip()
    if not name:
        raise ValueError("artifact_name must not be empty")
    if any(ch in name for ch in ('/', '\\')):
        raise ValueError("artifact_name must be a single directory name")
    return name


def preprocess_dataset(
    train_file: str | Path,
    val_file: str | Path,
    project_root: str | Path = PROJECT_ROOT,
    tokenizer_name: str = "char",
    vocab_size: int | None = None,
    artifact_name: str | None = None,
    dtype: str = "auto",
) -> PreprocessResult:
    """Train a tokenizer on train text and encode train/val text.

    Args:
        train_file: Training split text file.
        val_file: Validation split text file.
        project_root: Project root containing `trained_tokenizers` and `data`.
        tokenizer_name: Tokenizer implementation to use. Supports `char` and `bpe`.
        vocab_size: Target vocabulary size for BPE tokenizers. Ignored by `char`.
        artifact_name: Directory name under both output roots. Defaults to tokenizer_name.
        dtype: Binary token id dtype: `auto`, `uint16`, or `uint32`.
    """
    train_path = Path(train_file)
    val_path = Path(val_file)
    if not train_path.is_file():
        raise FileNotFoundError(f"Training file does not exist: {train_path}")
    if not val_path.is_file():
        raise FileNotFoundError(f"Validation file does not exist: {val_path}")

    train_text = train_path.read_text(encoding="utf-8")
    val_text = val_path.read_text(encoding="utf-8")
    if not train_text:
        raise ValueError("train_file must not be empty")
    if not val_text:
        raise ValueError("val_file must not be empty")

    artifact = resolve_artifact_name(tokenizer_name, artifact_name)
    root_path = Path(project_root)
    processed_dir = root_path / "data" / "processed" / artifact
    tokenizer_dir = root_path / "trained_tokenizers" / artifact

    # --- 1. train tokenizer ---
    tokenizer = build_tokenizer(tokenizer_name, vocab_size=vocab_size)
    tokenizer.train(train_text)

    # --- 2. encode training set ---
    train_ids = tokenizer.encode(train_text)
    assert tokenizer.decode(train_ids) == train_text, "Training set encoding is not reversible"

    # --- 3. encode validation set ---
    val_ids = tokenizer.encode(val_text)

    # --- 4. save encoded sets and tokenizer ---
    token_dtype = choose_token_dtype(tokenizer.vocab_size, dtype=dtype)

    processed_dir.mkdir(parents=True, exist_ok=True)
    tokenizer_dir.mkdir(parents=True, exist_ok=True)
    train_bin_path = processed_dir / "train.bin"
    val_bin_path = processed_dir / "val.bin"
    meta_path = processed_dir / "meta.json"

    tokenizer.save(tokenizer_dir)
    write_token_ids(train_ids, train_bin_path, token_dtype)
    write_token_ids(val_ids, val_bin_path, token_dtype)

    meta = {
        "tokenizer_type": tokenizer.tokenizer_type,
        "tokenizer_name": tokenizer_name,
        "artifact_name": artifact,
        "vocab_size": tokenizer.vocab_size,
        "dtype": token_dtype.name,
        "train_tokens": len(train_ids),
        "val_tokens": len(val_ids),
        "train_file": str(train_path),
        "val_file": str(val_path),
        "processed_dir": str(processed_dir),
        "tokenizer_dir": str(tokenizer_dir),
    }
    meta_path.write_text(
        json.dumps(meta, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    return PreprocessResult(
        processed_dir=processed_dir,
        tokenizer_dir=tokenizer_dir,
        train_bin_path=train_bin_path,
        val_bin_path=val_bin_path,
        meta_path=meta_path,
        train_tokens=len(train_ids),
        val_tokens=len(val_ids),
        vocab_size=tokenizer.vocab_size,
        dtype=token_dtype.name,
        tokenizer_name=tokenizer_name,
        artifact_name=artifact,
    )


def parse_args() -> argparse.Namespace:
    """Parse dataset and tokenizer parameters."""
    parser = argparse.ArgumentParser(
        description="Train a tokenizer on train text and encode train/val splits."
    )
    parser.add_argument("--train-file", required=True, help="Path to train.txt.")
    parser.add_argument("--val-file", required=True, help="Path to val.txt.")
    parser.add_argument(
        "--project-root",
        default=str(PROJECT_ROOT),
        help="Project root. Outputs go to trained_tokenizers/<A> and data/processed/<A>.",
    )
    parser.add_argument("--tokenizer", default="char", help="Tokenizer name. Supports: char, bpe.")
    parser.add_argument(
        "--vocab-size",
        type=int,
        default=None,
        help="Target vocabulary size for BPE tokenizers, e.g. 257, 384, 1024, 8192.",
    )
    parser.add_argument(
        "--artifact-name",
        default=None,
        help="Directory name A for trained_tokenizers/A and data/processed/A. Defaults to tokenizer name.",
    )
    parser.add_argument(
        "--dtype",
        default="auto",
        choices=("auto", "uint16", "uint32"),
        help="Integer dtype used for train.bin and val.bin.",
    )
    return parser.parse_args()


def main_preprocess(args: argparse.Namespace | None = None) -> PreprocessResult:
    """Run preprocessing in two stages: train tokenizer, then encode train and val."""
    if args is None:
        args = parse_args()

    result = preprocess_dataset(
        train_file=args.train_file,
        val_file=args.val_file,
        project_root=args.project_root,
        tokenizer_name=args.tokenizer,
        vocab_size=args.vocab_size,
        artifact_name=args.artifact_name,
        dtype=args.dtype,
    )
    print(
        f"Wrote train={result.train_bin_path} ({result.train_tokens} tokens), "
        f"val={result.val_bin_path} ({result.val_tokens} tokens), "
        f"tokenizer_dir={result.tokenizer_dir}, "
        f"tokenizer={result.tokenizer_name}, artifact={result.artifact_name}, "
        f"vocab_size={result.vocab_size}, dtype={result.dtype}"
    )
    return result


if __name__ == "__main__":
    main_preprocess()



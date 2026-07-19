"""Split one raw text file into train and validation text files.

The split preserves the original order. This is important for language-modeling
experiments because random character-level shuffling would destroy local text
continuity.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class SplitResult:
    train_path: Path
    val_path: Path
    train_chars: int
    val_chars: int
    split_index: int
    train_ratio: float


def split_text_file(
    input_file: str | Path,
    output_dir: str | Path,
    train_ratio: float = 0.9,
    train_filename: str = "train.txt",
    val_filename: str = "val.txt",
) -> SplitResult:
    """Split a single text file into train and validation files.

    Args:
        input_file: Path to the raw text file.
        output_dir: Directory where split files will be written.
        train_ratio: Fraction of the text assigned to train, between 0 and 1.
        train_filename: Output filename for the training text.
        val_filename: Output filename for the validation text.
    """
    if not 0 < train_ratio < 1:
        raise ValueError("train_ratio must be between 0 and 1")

    input_path = Path(input_file)
    if not input_path.is_file():
        raise FileNotFoundError(f"Input file does not exist: {input_path}")

    text = input_path.read_text(encoding="utf-8")
    if len(text) < 2:
        raise ValueError("input_file must contain at least 2 characters")

    split_index = int(len(text) * train_ratio)
    if split_index <= 0 or split_index >= len(text):
        raise ValueError("train_ratio creates an empty train or validation split")

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    train_path = output_path / train_filename
    val_path = output_path / val_filename
    train_text = text[:split_index]
    val_text = text[split_index:]

    train_path.write_text(train_text, encoding="utf-8")
    val_path.write_text(val_text, encoding="utf-8")

    return SplitResult(
        train_path=train_path,
        val_path=val_path,
        train_chars=len(train_text),
        val_chars=len(val_text),
        split_index=split_index,
        train_ratio=train_ratio,
    )


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments for a single-file train/val split."""
    parser = argparse.ArgumentParser(description="Split one raw text file into train/val text files.")
    parser.add_argument("--input-file", required=True, help="Path to the raw text file.")
    parser.add_argument("--output-dir", required=True, help="Directory for train.txt and val.txt.")
    parser.add_argument("--train-ratio", type=float, default=0.9, help="Train split ratio, between 0 and 1.")
    parser.add_argument("--train-filename", default="train.txt", help="Training split filename.")
    parser.add_argument("--val-filename", default="val.txt", help="Validation split filename.")
    return parser.parse_args()


def main() -> None:
    """Run the split command and print a compact summary."""
    args = parse_args()
    result = split_text_file(
        input_file=args.input_file,
        output_dir=args.output_dir,
        train_ratio=args.train_ratio,
        train_filename=args.train_filename,
        val_filename=args.val_filename,
    )
    print(
        f"Wrote train={result.train_path} ({result.train_chars} chars), "
        f"val={result.val_path} ({result.val_chars} chars), "
        f"train_ratio={result.train_ratio}"
    )


if __name__ == "__main__":
    main()

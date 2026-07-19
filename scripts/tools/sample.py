"""Sample text from checkpoints produced by scripts.tools.run_train."""

from __future__ import annotations

import argparse
import sys
from contextlib import nullcontext
from pathlib import Path
from typing import Any

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.model import GPT, GPTConfig
from scripts.tokenizers import BPEBaseTokenizer, BaseTokenizer, CharTokenizer


TOKENIZER_LOADERS = {
    "char": CharTokenizer.load,
    "bpe": BPEBaseTokenizer.load,
}


def build_arg_parser() -> argparse.ArgumentParser:
    """Create the CLI parser for checkpoint sampling."""
    parser = argparse.ArgumentParser(description="Sample text from a trained GPT checkpoint.")
    parser.add_argument("--checkpoint", required=True, help="Path to a ckpt_iter_*.pt file from a training run.")
    parser.add_argument("--start", default="\n", help='Prompt text, or "FILE:path/to/prompt.txt".')
    parser.add_argument("--num-samples", type=int, default=1, help="Number of samples to generate.")
    parser.add_argument("--max-new-tokens", type=int, default=100, help="Tokens to append per sample.")
    parser.add_argument("--temperature", type=float, default=0.8, help="Sampling temperature.")
    parser.add_argument("--top-k", type=int, default=None, help="Keep only the top-k logits before sampling.")
    parser.add_argument("--top-p", type=float, default=None, help="Keep the smallest nucleus with cumulative probability <= p.")
    parser.add_argument("--strategy", choices=["sample", "greedy"], default="sample", help="Token selection strategy.")
    parser.add_argument("--seed", type=int, default=1337, help="Random seed for sampling.")
    parser.add_argument("--device", default="cpu", help="Torch device, e.g. cpu, cuda, cuda:0.")
    parser.add_argument(
        "--dtype",
        choices=["float32", "bfloat16", "float16"],
        default="float32",
        help="Autocast dtype used on CUDA devices.",
    )
    parser.add_argument("--compile", action="store_true", help="Compile the model with torch.compile.")
    return parser


def _strip_compile_prefix(state_dict: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Remove torch.compile's _orig_mod. prefix from checkpoint keys if present."""
    unwanted_prefix = "_orig_mod."
    return {
        key[len(unwanted_prefix) :] if key.startswith(unwanted_prefix) else key: value
        for key, value in state_dict.items()
    }


def load_checkpoint_model(checkpoint_path: str | Path, device: str = "cpu") -> tuple[GPT, dict[str, Any]]:
    """Load a GPT model and raw checkpoint dictionary from a saved checkpoint."""
    path = Path(checkpoint_path)
    if not path.is_file():
        raise FileNotFoundError(f"Checkpoint does not exist: {path}")

    checkpoint = torch.load(path, map_location=device)
    if "model_args" not in checkpoint or "model" not in checkpoint:
        raise ValueError(f"Checkpoint missing model_args or model state: {path}")

    model = GPT(GPTConfig(**checkpoint["model_args"]))
    model.load_state_dict(_strip_compile_prefix(checkpoint["model"]))
    model.eval()
    model.to(device)
    return model, checkpoint


def load_tokenizer_from_checkpoint(checkpoint: dict[str, Any]) -> BaseTokenizer:
    """Load the tokenizer referenced by checkpoint dataset metadata."""
    dataset_meta = checkpoint.get("dataset_meta")
    if not isinstance(dataset_meta, dict):
        raise ValueError("Checkpoint missing dataset_meta required to load tokenizer.")

    tokenizer_type = dataset_meta.get("tokenizer_type") or dataset_meta.get("tokenizer_name")
    tokenizer_dir = dataset_meta.get("tokenizer_dir")
    if tokenizer_type not in TOKENIZER_LOADERS:
        raise ValueError(f"Unsupported tokenizer type in checkpoint: {tokenizer_type}")
    if tokenizer_dir is None:
        raise ValueError("Checkpoint dataset_meta missing tokenizer_dir.")

    return TOKENIZER_LOADERS[tokenizer_type](tokenizer_dir)


def read_start_text(start: str) -> str:
    """Return literal prompt text, expanding FILE: prompts from disk."""
    if not start.startswith("FILE:"):
        return start
    prompt_path = Path(start[5:])
    if not prompt_path.is_file():
        raise FileNotFoundError(f"Prompt file does not exist: {prompt_path}")
    return prompt_path.read_text(encoding="utf-8")


def sample_text(
    model: torch.nn.Module,
    tokenizer: BaseTokenizer,
    start: str,
    num_samples: int,
    max_new_tokens: int,
    temperature: float,
    top_k: int | None,
    top_p: float | None,
    strategy: str,
    device: str,
) -> list[str]:
    """Generate decoded text samples from a model and tokenizer."""
    start_ids = tokenizer.encode(start)
    x = torch.tensor(start_ids, dtype=torch.long, device=device)[None, ...]

    samples = []
    with torch.no_grad():
        for _ in range(num_samples):
            y = model.generate(
                x,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_k=top_k,
                top_p=top_p,
                strategy=strategy,
            )
            samples.append(tokenizer.decode(y[0].tolist()))
    return samples


def _autocast_context(device: str, dtype: str):
    """Create a no-op CPU context or CUDA autocast context for sampling."""
    device_type = "cuda" if "cuda" in device else "cpu"
    if device_type == "cpu":
        return nullcontext()
    ptdtype = {
        "float32": torch.float32,
        "bfloat16": torch.bfloat16,
        "float16": torch.float16,
    }[dtype]
    return torch.amp.autocast(device_type=device_type, dtype=ptdtype)


def main(argv: list[str] | None = None) -> list[str]:
    """Run checkpoint loading, tokenizer loading, and text generation from CLI args."""
    args = build_arg_parser().parse_args(argv)
    torch.manual_seed(args.seed)
    if "cuda" in args.device:
        torch.cuda.manual_seed(args.seed)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    model, checkpoint = load_checkpoint_model(args.checkpoint, device=args.device)
    tokenizer = load_tokenizer_from_checkpoint(checkpoint)
    if args.compile:
        model = torch.compile(model)

    start = read_start_text(args.start)
    with _autocast_context(args.device, args.dtype):
        samples = sample_text(
            model=model,
            tokenizer=tokenizer,
            start=start,
            num_samples=args.num_samples,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_k=args.top_k,
            top_p=args.top_p,
            strategy=args.strategy,
            device=args.device,
        )

    for index, sample in enumerate(samples, start=1):
        print(sample)
        if index != len(samples):
            print("---------------")
    return samples


if __name__ == "__main__":
    main()

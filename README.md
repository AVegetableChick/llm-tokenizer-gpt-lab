# LLM Tokenizer GPT Lab

This project keeps only the code needed for small tokenizer and GPT training experiments.

## Curated Source Code

- `scripts/minbpe`: BPE tokenizer implementation, tokenizer training entry point, and a small tokenizer test corpus.
- `scripts/nanoGPT`: minimal nanoGPT training/sampling code plus Shakespeare data preparation scripts.

The original downloaded folders under `J:\PythonProjects` are kept as full references:

- `J:\PythonProjects\minbpe-master`
- `J:\PythonProjects\nanoGPT-master`

## Suggested Environment

```powershell
conda create -n llm-lab python=3.10
conda activate llm-lab
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu126
pip install -r requirements.txt
```

## First Experiments

1. Run minbpe examples and tokenizer tests.
2. Train a small custom BPE tokenizer on text in `data/raw`.
3. Run nanoGPT Shakespeare character-level training.
4. Prepare BPE-tokenized data and compare it with character-level training.

## YAML Training Configs

Training configs live in `configs/`. Run a small GPT experiment by pointing
the training entry point at one YAML file:

```powershell
python scripts/tools/run_train.py --config configs/shakespeare_bpe_1025.yaml
```

The YAML file groups experiment settings into `data`, `model`, `train`, and
`output` sections so model size and training hyperparameters stay with the
experiment instead of being passed as long command-line argument lists.
Training uses `train.dtype: bfloat16` by default; set it to `float32` for a
full-precision comparison run.
Use `train.save_interval` to choose checkpoint cadence independently from
`train.eval_interval`, and `train.max_checkpoints` to keep only the newest
numbered checkpoints.
Each run also copies the source YAML to `train_config.yaml` in its output
directory and writes TensorBoard scalars under `tensorboard/`:

```powershell
tensorboard --logdir outputs/train/shakespeare_bpe_1025_smoke/tensorboard
```

Sample from a saved training checkpoint with the tokenizer recorded in its
metadata:

```powershell
python scripts/tools/sample.py --checkpoint outputs/train/shakespeare_bpe_1025_smoke/ckpt_iter_002000.pt --start "To be" --max-new-tokens 100 --top-p 0.9
```

Use greedy decoding when you want deterministic argmax generation:

```powershell
python scripts/tools/sample.py --checkpoint outputs/train/shakespeare_bpe_1025_smoke/ckpt_iter_002000.pt --start "To be" --max-new-tokens 100 --strategy greedy
```

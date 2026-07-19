"""Loss functions for causal language-model experiments."""

from __future__ import annotations

import torch
from torch.nn import functional as F


def causal_lm_loss(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """Compute next-token cross entropy for logits shaped [B, T, vocab]."""
    return F.cross_entropy(
        logits.view(-1, logits.size(-1)),
        targets.view(-1),
        ignore_index=-1,    # skip the loss calculation of the target tokens set to -1
    )

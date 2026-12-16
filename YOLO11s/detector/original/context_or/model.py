"""Preserves the original ContextResidualHead state-dict keys and arithmetic."""
import hashlib

import torch
from torch import nn


class ContextResidualHead(nn.Module):
    def __init__(self, context_dim, hidden_dim=128, dropout=0.2):
        super().__init__()
        if context_dim < 1 or hidden_dim < 1 or not 0 <= dropout < 1:
            raise ValueError("Invalid head dimensions/dropout")
        self.context_mlp = nn.Sequential(
            nn.Linear(context_dim, hidden_dim), nn.LayerNorm(hidden_dim),
            nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden_dim, 1),
        )
        self.alpha = nn.Parameter(torch.zeros(()))

    def forward(self, context_regions, candidate_confidence, mask):
        if context_regions.ndim != 3 or candidate_confidence.ndim != 2 or mask.ndim != 2:
            raise ValueError("Expected [B,K,D], [B,K], [B,K]")
        if context_regions.shape[:2] != mask.shape or candidate_confidence.shape != mask.shape:
            raise ValueError("Misaligned candidate tensors")
        mask = mask.bool()
        confidence = candidate_confidence.float().clamp(0.0, 1.0)
        base_score = (confidence * mask.float()).amax(dim=1)
        delta = self.context_mlp(context_regions.float()).squeeze(-1)
        masked = delta.masked_fill(~mask, torch.finfo(delta.dtype).min)
        context_delta = torch.where(mask.any(dim=1), masked.amax(dim=1),
                                    torch.zeros_like(base_score))
        base_logit = torch.logit(base_score.clamp(1e-6, 1.0 - 1e-6))
        return base_logit + torch.tanh(self.alpha) * context_delta, base_score, context_delta


def initialize_head(model, seed):
    # Name-derived RNG from the source matrix. This hashes a short seed string,
    # not files, data, caches or checkpoints.
    for name, module in model.named_modules():
        if isinstance(module, (nn.Linear, nn.LayerNorm)):
            value = int.from_bytes(hashlib.sha256(f"{seed}:{name}".encode()).digest()[:8],
                                   "little") % (2**31)
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(value)
                module.reset_parameters()


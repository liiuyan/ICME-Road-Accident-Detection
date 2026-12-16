"""RT-DETR-R18 external classifier. Checkpoint keys match the dual-pooling runs."""
import hashlib
import torch
from torch import nn
from torch.nn import functional as F


def dual_pool(grid):
    """Pool the CPU FP32 [256,H,W] feature map, average first and maximum second."""
    return torch.cat([F.adaptive_avg_pool2d(grid,1).flatten(), F.adaptive_max_pool2d(grid,1).flatten()])


class G3(nn.Module):
    def __init__(self, seed):
        super().__init__()
        # Preserve the archived per-layer initialization without consuming the caller's RNG.
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            self.context_mlp = nn.Sequential(nn.Linear(512,128), nn.LayerNorm(128),
                                             nn.GELU(), nn.Dropout(.2), nn.Linear(128,1))
            self.alpha = nn.Parameter(torch.zeros(()))
            for name, module in self.named_modules():
                if isinstance(module,(nn.Linear,nn.LayerNorm)):
                    key = int.from_bytes(hashlib.sha256(f"{seed}:{name}".encode()).digest()[:8],"little")
                    torch.manual_seed(key % (2**31))
                    module.reset_parameters()

    def forward(self, rows):
        device = self.alpha.device
        # Every image contributes its full feature map, including images without proposals.
        pooled = torch.stack([row["pooled"] for row in rows]).to(device)
        raw = self.context_mlp(pooled[:, None, :]).squeeze(-1).squeeze(-1)
        logits = self.alpha.tanh() * raw
        return logits, logits.sigmoid(), torch.ones_like(logits, dtype=torch.bool)

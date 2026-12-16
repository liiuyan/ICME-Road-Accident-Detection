# r18_heads.py
import torch
from torch import nn
from torch.nn import functional as F
from aim_layers import AttentionPoolingClassifier
from dsmil import BClassifier, FCLayer, MILNet


class ClassPool(torch.autograd.Function):
    @staticmethod
    def forward(ctx, maps):
        ctx.shape = maps.shape
        return maps.mean(dim=1, keepdim=True)

    @staticmethod
    def backward(ctx, grad):
        # Match the author's ClassWisePool backward for one class and eight maps.
        return grad.expand(ctx.shape).contiguous()


class Wildcat(nn.Module):
    def __init__(self):
        super().__init__()
        self.maps = nn.Conv2d(256, 8, 1)

    def forward(self, grid):
        responses = ClassPool.apply(self.maps(grid)).flatten(1)
        ordered = responses.sort(dim=1, descending=True).values
        k = max(1, round(ordered.shape[1] * 0.2))
        return (ordered[:, :k].mean(1) + 0.7 * ordered[:, -k:].mean(1)) / 2


class Bilinear(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(256 * 256, 2)

    def forward(self, grid):
        x = grid.flatten(2)
        gram = (x @ x.transpose(1, 2)) / x.shape[2]
        desc = (gram.sign() * gram.abs().sqrt()).flatten(1)
        return self.linear(F.normalize(desc, dim=1, eps=1e-12))


def make_grid_head(name):
    if name == "wildcat":
        return Wildcat()
    if name == "bcnn":
        return Bilinear()
    if name == "aim":
        return AttentionPoolingClassifier(256, 2, num_heads=8)
    if name == "dsmil":
        return MILNet(FCLayer(256, 1), BClassifier(256, 1, dropout_v=0,
                      nonlinear=True, passing_v=False))
    raise ValueError(name)


def grid_scores(name, head, grid):
    """Return logits needed by the loss and one accident probability per image."""
    if name == "wildcat":
        z = head(grid)
        return z, z.sigmoid()
    tokens = grid.flatten(2).transpose(1, 2)
    if name in ("aim", "bcnn"):
        z = head(tokens if name == "aim" else grid)
        return z, z.softmax(dim=1)[:, 1]
    if name != "dsmil":
        raise ValueError(name)
    instance, bag = [], []
    for positions in tokens:
        local, pooled, _, _ = head(positions)
        instance.append(local.max(dim=0).values.reshape(()))
        bag.append(pooled.reshape(()))
    local, pooled = torch.stack(instance), torch.stack(bag)
    return (local, pooled), (local.sigmoid() + pooled.sigmoid()) / 2


def ablation_rows(name, rows):
    """Change only the pooled channels. Preserve native q for M0 and reporting."""
    changed = []
    for row in rows:
        r = dict(row)
        g, m = torch.as_tensor(r["pooled"]).reshape(512).chunk(2)
        if name == "avg":
            r["pooled"] = torch.cat((g, g))
        elif name == "max":
            r["pooled"] = torch.cat((m, m))
        else:
            raise ValueError(name)
        changed.append(r)
    return changed

import torch
from torch import nn
from torch.nn import functional as F
from cvpr_exp.models import build


class ClassPool(torch.autograd.Function):
    @staticmethod
    def forward(ctx, maps):
        ctx.input_shape = maps.shape
        return maps.mean(dim=1, keepdim=True)

    @staticmethod
    def backward(ctx, grad):
        # 作者单类 ClassWisePool 的每张图都收到完整上游梯度。
        return grad.expand(ctx.input_shape).contiguous()


class Wildcat(nn.Module):
    def __init__(self):
        super().__init__()
        self.maps = nn.Conv2d(256, 8, 1)

    def forward(self, grid):
        positions = ClassPool.apply(self.maps(grid)).flatten(1)
        ordered = positions.sort(dim=1, descending=True).values
        k = max(1, round(.2 * ordered.shape[1]))
        return (ordered[:, :k].mean(1) + .7 * ordered[:, -k:].mean(1)) / 2


class Bilinear(nn.Module):
    def __init__(self):
        super().__init__()
        self.classifier = nn.Linear(256 * 256, 2)

    def forward(self, grid):
        x = grid.flatten(2)
        gram = x.bmm(x.transpose(1, 2)) / x.shape[-1]
        descriptor = (gram.sign() * gram.abs().sqrt()).flatten(1)
        return self.classifier(F.normalize(descriptor, dim=1, eps=1e-12))


def make_head(name, seed):
    if name in {"ours", "avg", "max"}:
        from g3 import G3
        return G3(seed)
    historical = {"csra": "P1-I", "mldecoder": "P4-I", "deepsets": "P5-I",
                  "swl_iou": "S7"}
    if name in historical:
        return build(historical[name], seed)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        if name == "wildcat":
            return Wildcat()
        if name == "bcnn":
            return Bilinear()
        if name == "aim":
            from aim_layers import AttentionPoolingClassifier
            return AttentionPoolingClassifier(
                dim=256, out_features=2, num_heads=8, num_queries=1,
                use_batch_norm=True, qkv_bias=False, linear_bias=False, average_pool=True)
        if name == "dsmil":
            from dsmil import BClassifier, FCLayer, MILNet
            return MILNet(FCLayer(256, 1), BClassifier(
                256, 1, dropout_v=0, nonlinear=True, passing_v=False))
    raise ValueError(name)


def grid_scores(name, head, grid):
    # 第一个返回量用于该方法的损失，第二个是可独立阈值判定的事故概率。
    if name == "wildcat":
        z = head(grid)
        return z, z.sigmoid()
    if name == "bcnn":
        z = head(grid)
        return z, z.softmax(dim=1)[:, 1]
    tokens = grid.flatten(2).transpose(1, 2)
    if name == "aim":
        z = head(tokens)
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
    # 原始 q、M0 和归档行供本体及分层评估使用；只改送入模块的副本。
    prepared = []
    for row in rows:
        item = dict(row)
        avg, maximum = torch.as_tensor(item["pooled"], dtype=torch.float32).reshape(512).chunk(2)
        if name == "avg":
            item["pooled"] = torch.cat((avg, avg))
        elif name == "max":
            item["pooled"] = torch.cat((maximum, maximum))
        else:
            raise ValueError(name)
        prepared.append(item)
    return prepared

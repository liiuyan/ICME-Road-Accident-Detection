import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence
from cvpr_exp.models import build
from g3 import G3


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
    historical = {"csra": "P1-I", "mldecoder": "P4-I", "deepsets": "P5-I",
                  "swl_iou": "S7", "avg": "G3", "max": "G3", "ours": "G3"}
    if name in {"ours", "avg", "max"}:
        return G3(seed)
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


def swl_image_score(head, candidates):
    # Inference-only specialization of the archived native SWL scorer.
    # The padded recurrent output retains its original slot BN and attention mask.
    n = len(candidates)
    device = head.h0.device
    if n == 0:
        return torch.zeros(1, device=device), [False]
    assert n <= 300
    x = F.pad(candidates.to(device), (0, 0, 0, 300 - n)).unsqueeze(0)
    packed = pack_padded_sequence(x, [n], batch_first=True, enforce_sorted=False)
    hidden, _ = head.rnn(packed, head.init_hidden(1))
    hidden, _ = pad_packed_sequence(hidden, batch_first=True, total_length=300)
    lengths = torch.tensor([n], device=device)
    valid = torch.arange(300, device=device)[None, :] < lengths[:, None]
    dots = hidden.bmm(hidden.transpose(1, 2)) / lengths.sqrt()[:, None, None]
    context = dots.masked_fill(~valid[:, None, :], -torch.inf).softmax(2).bmm(hidden)
    values = head.classifier(hidden, context, x)
    return values[0, :n, 0].max().reshape(1), [True]


def aim_ragged(head, tokens):
    # Equal-length bags (including B1 online) use the original forward directly.
    lengths = [len(t) for t in tokens]
    if len(set(lengths)) == 1:
        return head(torch.stack(tokens))
    # One author BN update over every real position in the physical microbatch.
    # Then split before attention so that an image never attends to another.
    normalized = head.bn(torch.cat(tokens).T.unsqueeze(0)).squeeze(0).T
    nheads = head.num_heads
    dim = head.cls_token.shape[-1]
    query = head.cls_token.reshape(1, head.num_queries, nheads, dim // nheads).transpose(1, 2)
    result = []
    for t in normalized.split(lengths):
        key = head.k(t).reshape(1, len(t), nheads, dim // nheads).transpose(1, 2)
        value = head.v(t).reshape(1, len(t), nheads, dim // nheads).transpose(1, 2)
        attended = F.scaled_dot_product_attention(query, key, value)
        pooled = attended.transpose(1, 2).reshape(1, head.num_queries, dim).mean(1)
        result.append(head.linear(pooled))
    return torch.cat(result)


def grid_scores(name, head, grids):
    # Keep each native H,W. YOLO's rectangular canvases vary within a batch.
    if name in {"wildcat", "bcnn"}:
        z = torch.cat([head(grid.unsqueeze(0)) for grid in grids])
        return z, z.sigmoid() if name == "wildcat" else z.softmax(dim=1)[:, 1]
    tokens = [grid.flatten(1).T for grid in grids]
    if name == "aim":
        z = aim_ragged(head, tokens)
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

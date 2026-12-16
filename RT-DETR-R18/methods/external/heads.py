"""Independent external scores and joint decisions for Ours, GAP and GMP."""
import torch
from torch import nn
from torch.nn import functional as F

from asl_losses import AsymmetricLoss
from cvpr_exp import models
from r18_heads import ablation_rows, grid_scores, make_grid_head

EXTERNAL = ('csra', 'mldecoder', 'wildcat', 'deepsets', 'swl_iou', 'aim', 'bcnn', 'dsmil')
ABLATIONS = ('avg', 'max')
SPACE = frozenset(('csra', 'mldecoder', 'wildcat', 'aim', 'bcnn', 'dsmil'))
SETS = frozenset(('deepsets', 'swl_iou'))
LEGACY = {'csra': 'P1-I', 'mldecoder': 'P4-I', 'wildcat': 'P3-I', 'deepsets': 'P5-I', 'swl_iou': 'S7'}
JOINT = frozenset(('ours', *ABLATIONS))
ASL = AsymmetricLoss(gamma_neg=4, gamma_pos=0, clip=.05, eps=1e-8)
SOFT_MARGIN = nn.MultiLabelSoftMarginLoss(reduction='sum')


def build(name, seed):
    if name in JOINT:
        from g3 import G3
        return G3(seed)
    if name in ('csra', 'mldecoder', 'deepsets', 'swl_iou'):
        return models.build(LEGACY[name], seed)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        return make_grid_head(name)


def parameters(head):
    trainable = sum(p.numel() for p in head.parameters() if p.requires_grad)
    frozen = sum(p.numel() for p in head.parameters() if not p.requires_grad)
    return {'total': trainable + frozen, 'trainable': trainable, 'frozen': frozen}


def bilinear_descriptor(grid):
    x = grid.flatten(2)
    gram = (x @ x.transpose(1, 2)) / x.shape[2]
    desc = (gram.sign() * gram.abs().sqrt()).flatten(1)
    return F.normalize(desc, dim=1, eps=1e-12)


def forward(name, head, rows):
    """Inference inputs contain feature/candidate data, never ground-truth fields."""
    device = next(head.parameters()).device
    if name in JOINT:
        if name != 'ours':
            rows = ablation_rows(name, rows)
        return head(rows)
    if name == 'swl_iou':
        values, _, indices = head(rows)
        winners = torch.zeros(len(rows), device=device)
        eligible = torch.zeros(len(rows), device=device, dtype=torch.bool)
        for i, j in enumerate(indices):
            winners[j] = values[i, :len(rows[j]['candidates'])].max()
            eligible[j] = True
        return None, winners, eligible
    if name == 'deepsets':
        z = torch.stack([head.reader(row['candidates'].to(device)) for row in rows])
        score = z.sigmoid()
    elif name == 'bcnn' and 'descriptor' in rows[0]:
        z = head.linear(torch.stack([row['descriptor'] for row in rows]).to(device))
        score = z.softmax(1)[:, 1]
    else:
        grid = torch.stack([row['F'] for row in rows]).to(device)
        if name == 'csra':
            z = head.reader(grid).flatten()
            score = z.sigmoid()
        elif name == 'mldecoder':
            d = head.reader.decoder
            # Same pinned decoder-layer call and duplicate pooling as the historical head.
            memory = F.relu(d.embed_standart(grid.flatten(2).transpose(1, 2))).transpose(0, 1)
            queries = d.query_embed.weight[:, None, :].expand(-1, grid.shape[0], -1)
            output = d.layers[0](queries, memory).transpose(0, 1)
            z = (output[:, 0, :] @ d.duplicate_pooling[0]).flatten() + d.duplicate_pooling_bias[0]
            score = z.sigmoid()
        elif name == 'bcnn':
            z = head.linear(bilinear_descriptor(grid))
            score = z.softmax(1)[:, 1]
        else:
            z, score = grid_scores(name, head, grid)
    return z, score, torch.ones(len(rows), dtype=torch.bool, device=device)


def training_loss(name, head, features, labels, *, logical_n, targets=None, shuffle=False):
    if name == 'swl_iou':
        rows = [dict(row, swl_targets=target) for row, target in zip(features, targets)]
        values, supervision, present = head(rows, shuffle=shuffle)
        if not present:
            return None
        valid = supervision >= 0
        return F.mse_loss(values[valid], supervision[valid])
    z, _, _ = forward(name, head, features)
    y = torch.tensor(labels, device=next(head.parameters()).device, dtype=torch.long)
    if name == 'mldecoder':
        return ASL(z[:, None], y[:, None].to(z.dtype))
    if name == 'wildcat':
        return SOFT_MARGIN(z[:, None], y[:, None].to(z.dtype)) / logical_n
    if name in ('aim', 'bcnn'):
        return F.cross_entropy(z, y, reduction='sum') / logical_n
    if name == 'dsmil':
        local, bag = z
        y = y.to(local.dtype)
        return (F.binary_cross_entropy_with_logits(local, y) +
                F.binary_cross_entropy_with_logits(bag, y)) * .5
    return F.binary_cross_entropy_with_logits(z, y.to(z.dtype), reduction='sum') / logical_n


def final_prediction(name, m0, score, gate, threshold):
    branch = bool(gate) and score >= threshold
    return bool(m0 or branch) if name in JOINT else branch


@torch.no_grad()
def scores(name, head, rows):
    """Match the actual output dtype and comparison threshold for all consumers."""
    _, probabilities, eligible = forward(name, head, rows)
    if not torch.isfinite(probabilities).all() or not ((probabilities >= 0) & (probabilities <= 1)).all():
        raise FloatingPointError(f'{name}: invalid probability')
    return probabilities.tolist(), eligible.tolist()

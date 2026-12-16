import torch

def candidates(result, width, height):
    """Do not alter original postprocessing; clipping affects a Context-only copy."""
    raw = {key: result[key].detach().cpu().clone() for key in ('boxes', 'scores', 'labels')}
    assert raw['boxes'].dtype == raw['scores'].dtype == torch.float32
    assert raw['boxes'].shape == (300, 4) and raw['scores'].shape == raw['labels'].shape == (300,)
    assert raw['labels'].dtype == torch.int64 and (raw['labels'] == 0).all()
    assert len(raw['scores']) == len(raw['boxes']) == len(raw['labels']) == 300
    assert all(torch.isfinite(v).all() for v in raw.values())
    assert ((raw['scores'] >= 0) & (raw['scores'] <= 1)).all()
    keep = ((raw['labels'] == 0) & (raw['scores'] >= 0.001)).nonzero().flatten()
    filtered = {k: v[keep].clone() for k, v in raw.items()}
    boxes, scores = filtered['boxes'], filtered['scores']
    clipped = boxes.clone()
    clipped[:, [0, 2]] = clipped[:, [0, 2]].clamp(0, width)
    clipped[:, [1, 3]] = clipped[:, [1, 3]].clamp(0, height)
    order = scores.argsort(descending=True)[:12]  # Preserve default CPU tie behavior.
    raw_invalid = (boxes[:, 2:] <= boxes[:, :2]).any(1)
    clipped_invalid = (clipped[:, 2:] <= clipped[:, :2]).any(1)
    # User-approved Q2 amendment: never drop or repair an unused finite invalid box.
    # Only selected geometry is consumed by Context; all nonfinite values still stop above.
    assert not raw_invalid[order].any(), 'Selected raw candidate geometry invalid; stop'
    assert not clipped_invalid[order].any(), 'Selected clipped geometry invalid; stop'
    invalid_indices = (raw_invalid | clipped_invalid).nonzero().flatten()
    full_order = scores.argsort(descending=True).tolist() if len(invalid_indices) else []
    unused_invalid = [dict(filtered_index=i, raw_index=int(keep[i]),
        rank_1based=full_order.index(i) + 1, score=float(scores[i]),
        raw_box=boxes[i].tolist(), clipped_box=clipped[i].tolist(),
        raw_degenerate=bool(raw_invalid[i]), clipped_degenerate=bool(clipped_invalid[i]))
        for i in invalid_indices.tolist()]
    indices = torch.full((12,), -1, dtype=torch.int64)
    indices[:len(order)] = keep[order]
    mask = torch.arange(12) < len(order)
    confidence = torch.zeros(12, dtype=torch.float32)
    confidence[:len(order)] = scores[order]
    return dict(raw=raw, filtered=filtered, filter_indices=keep, clipped=clipped,
        top12_filtered_indices=order, top12_raw_indices=indices,
        confidence=confidence, mask=mask, unused_invalid=unused_invalid,
        m0=scores.max() if len(scores) else torch.tensor(0., dtype=torch.float32),
        gate=bool(len(scores)))

def normalized_candidates(item,width,height):
 # P5/SWL require stable descending score; original Top12 order remains separate.
 order=torch.argsort(item['filtered']['scores'],descending=True,stable=True)
 boxes=item['filtered']['boxes'][order].clone();scores=item['filtered']['scores'][order]
 xywh=boxes.clone();xywh[:,2:]-=xywh[:,:2]
 six=torch.cat([scores[:,None],torch.ones(len(scores),1),xywh/torch.tensor([width,height,width,height])],1)
 return six,xywh,item['filter_indices'][order]

"""Protocol v4 image selection, independent of official box-AP training control."""
import hashlib
import json
import random
from pathlib import Path
import numpy as np
import torch

SOURCE_COMMIT = '956d1709314c2c6a4df6f34de232054578a7449f'
FLOOR = 0.001


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def atomic_json(path, data):
    path = Path(path); tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False))
    tmp.replace(path)


def atomic_torch(path, data):
    path = Path(path); tmp = path.with_suffix(path.suffix + '.tmp')
    torch.save(data, tmp); tmp.replace(path)


def counts(y, scores, threshold):
    p = np.asarray(scores, dtype=np.float64) >= threshold
    y = np.asarray(y, dtype=bool)
    tp, tn, fp, fn = [int(v) for v in ((p & y).sum(), (~p & ~y).sum(), (p & ~y).sum(), (~p & y).sum())]
    return dict(TP=tp, TN=tn, FP=fp, FN=fn, Precision=tp/(tp+fp) if tp+fp else 0., Recall=tp/(tp+fn) if tp+fn else 0., F1=2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0.)


def compare(a, b):
    """Exact F1 fraction comparison, then fewer FP; no rounded metrics."""
    if b is None: return 1
    an, ad = 2*a['TP'], max(1,2*a['TP']+a['FP']+a['FN'])
    bn, bd = 2*b['TP'], max(1,2*b['TP']+b['FP']+b['FN'])
    delta = an*bd-bn*ad
    return (1 if delta>0 else -1) if delta else ((b['FP']>a['FP'])-(b['FP']<a['FP']))


def choose_threshold(y, scores):
    scores = np.asarray(scores, dtype=np.float64)
    assert np.isfinite(scores).all() and ((scores==0)|(scores>=FLOOR)).all()
    candidates = sorted({FLOOR, *scores[scores>0].tolist(), float(np.nextafter(max(FLOOR,float(scores.max())),np.inf))})
    best = None
    for t in candidates:
        c = dict(threshold=t, **counts(y,scores,t))
        cmp = compare(c,best)
        if cmp>0 or (cmp==0 and t>best['threshold']): best=c
    best['threshold_hex']=float(best['threshold']).hex()
    best['threshold_candidates']=len(candidates)
    return best


def rng_state():
    return dict(python=random.getstate(),numpy=np.random.get_state(),torch=torch.get_rng_state(),cuda=torch.cuda.get_rng_state_all())


def restore_rng(s):
    random.setstate(s['python']); np.random.set_state(s['numpy']); torch.set_rng_state(s['torch']); torch.cuda.set_rng_state_all(s['cuda'])


class ImageSelection:
    def __init__(self, output_dir, manifest, identity):
        self.root = Path(output_dir)/'image_selection'; self.root.mkdir(exist_ok=True)
        records=json.loads(Path(manifest).read_text())
        self.truth={int(r['image_id']):r for r in records if r['split']=='val'}
        assert len(self.truth)==636
        self.identity=identity
        self.best=json.loads((self.root/'best.json').read_text()) if (self.root/'best.json').exists() else None
        history=self.root/'history.jsonl'
        self.sequence=len(history.read_text().splitlines()) if history.exists() else 0
        self.begin()

    def begin(self):
        self.rows={}; self.boxes={}

    def collect(self, targets, results):
        for target,result in zip(targets,results):
            iid=int(target['image_id'].item()); assert iid in self.truth and iid not in self.rows
            scores=result['scores'].detach().float().cpu().numpy()
            labels=result['labels'].detach().cpu().numpy()
            assert np.isfinite(scores).all()
            keep=(labels==0)&(scores>=FLOOR)
            score=float(scores[keep].max()) if keep.any() else 0.
            self.rows[iid]=dict(self.truth[iid],score=score)
            self.boxes[iid]=dict(scores=scores[keep].tolist(),labels=labels[keep].tolist(),boxes=result['boxes'].detach().float().cpu().numpy()[keep].tolist())

    def finish(self, module, epoch, stage, box_metrics, ema_updates, internal_epoch):
        assert set(self.rows)==set(self.truth), 'Incomplete validation is never a selection candidate'
        rows=[self.rows[k] for k in sorted(self.rows)]
        selection=choose_threshold([r['y_true'] for r in rows],[r['score'] for r in rows])
        self.sequence+=1
        rec=dict(self.identity,**selection,validation_sequence=self.sequence,outer_epoch=epoch,completed_epoch=epoch+1,internal_last_epoch=internal_epoch,stage=stage,ema=True,ema_updates=ema_updates,inference_precision='float32, autocast disabled',candidate_floor=FLOOR,postprocess={'branch':'EMA eval_idx=-1','num_top_queries':300,'NMS':False,'remap_mscoco_category':False,'score':'max accident; empty=0'},box_metrics=box_metrics,validation_count=len(rows),source_commit=SOURCE_COMMIT,public_rules='2026-09-18-v4')
        # Strict improvement only: across rounds tied F1/FP keeps the earliest snapshot.
        improved=compare(rec,self.best)>0
        rec['improved']=improved
        if improved:
            path=self.root/f'ema_best_seq{self.sequence:04d}.pth'
            atomic_torch(path,dict(model={k:v.detach().cpu().clone() for k,v in module.state_dict().items()},selection=rec))
            rec.update(checkpoint=str(path),checkpoint_sha256=sha256(path))
            for r in rows:
                r.update(threshold=rec['threshold'],prediction=int(r['score']>=rec['threshold']))
            atomic_json(self.root/f'val_seq{self.sequence:04d}.json',rows)
            atomic_json(self.root/f'boxes_seq{self.sequence:04d}.json',self.boxes)
            atomic_json(self.root/'best.json',rec); self.best=rec
        with (self.root/'history.jsonl').open('a') as f: f.write(json.dumps(rec,ensure_ascii=False,allow_nan=False)+'\n')
        print('IMAGE_SELECTION '+json.dumps(rec,ensure_ascii=False),flush=True)
        return rec


def save_recovery(solver, outer_epoch, best_stat, best_stat_print, top1):
    """Save effective official state after its stage reload, plus loop/RNG metadata."""
    state=solver.state_dict()
    state['experiment_resume']=dict(outer_epoch=outer_epoch,best_stat=best_stat,best_stat_print=best_stat_print,top1=top1,rng=rng_state(),ema_decay_attribute=solver.ema.decay,image_validation_sequence=solver.image_selection.sequence)
    atomic_torch(solver.output_dir/'recovery_latest.pth',state)
    atomic_json(solver.output_dir/'progress.json',dict(outer_epoch=outer_epoch,completed_epochs=outer_epoch+1,internal_last_epoch=solver.last_epoch,ema_updates=solver.ema.updates,ema_decay_attribute=solver.ema.decay,ema_effective_decay=solver.ema.decay_fn(solver.ema.updates),image_validation_sequence=solver.image_selection.sequence))

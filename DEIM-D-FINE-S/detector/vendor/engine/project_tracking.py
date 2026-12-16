"""Additive experiment records. Native training decisions remain in DetSolver."""
import csv
import hashlib
import json
import os
import random
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from .project_metrics import choose_threshold, improves


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1024*1024), b''):
            h.update(block)
    return h.hexdigest()


def atomic_json(path, value):
    path = Path(path)
    temp = path.with_name(path.name + '.tmp')
    with temp.open('w') as f:
        json.dump(value, f, indent=2, allow_nan=False)
        f.write('\n')
        f.flush()
        os.fsync(f.fileno())
    os.replace(temp, path)


def atomic_save(value, path):
    path = Path(path)
    temp = path.with_name(path.name + '.tmp')
    torch.save(value, temp)
    with temp.open('rb') as f:
        os.fsync(f.fileno())
    os.replace(temp, path)


def rng_state():
    return {'python': random.getstate(), 'numpy': np.random.get_state(),
            'torch': torch.get_rng_state(), 'cuda': torch.cuda.get_rng_state_all()}


def restore_rng(state):
    random.setstate(state['python'])
    np.random.set_state(state['numpy'])
    torch.set_rng_state(state['torch'])
    torch.cuda.set_rng_state_all(state['cuda'])


class ImageSelection:
    """Disk history is independent of native stage-reload state dictionaries."""
    def __init__(self, solver):
        self.config = solver.cfg.yaml_cfg['project']
        self.output = solver.output_dir / 'image_selection'
        self.output.mkdir(exist_ok=True)
        with open(self.config['image_manifest']) as f:
            self.rows = [r for r in csv.DictReader(f) if r['split'] == 'val']
        self.rows.sort(key=lambda r: int(r['image_id']))
        assert len(self.rows) == 636 and len({r['image_id'] for r in self.rows}) == 636
        pointer = self.output / 'selected.json'
        self.best = json.loads(pointer.read_text()) if pointer.exists() else None
        if self.best:
            assert sha256(self.output / self.best['checkpoint']) == self.best['checkpoint_sha256']
        history = self.output / 'history.jsonl'
        records = [json.loads(line) for line in history.read_text().splitlines()] if history.exists() else []
        self.sequence = len(records)
        assert [r['validation_sequence'] for r in records] == list(range(1,self.sequence+1)), 'invalid selection history sequence'
        winners = [r for r in records if r['improved']]
        # A crash between the pointer and history writes must fail closed on resume.
        # Never silently accept a future pointer or discard completed candidates.
        assert self.best == (winners[-1] if winners else None), 'selection pointer/history commit mismatch'
        solver.evaluator.project_capture = True

    def consider(self, solver, epoch, stats, evaluator):
        assert solver.ema is not None, 'protocol requires actual EMA snapshot'
        predictions = evaluator.project_predictions
        assert set(predictions) == {int(r['image_id']) for r in self.rows}, 'incomplete/duplicate val coverage'
        scores = [predictions[int(r['image_id'])]['image_score'] for r in self.rows]
        candidate = choose_threshold([int(r['y_true']) for r in self.rows], scores)
        self.sequence += 1
        candidate.update(self.config)
        candidate.update(validation_sequence=self.sequence, actual_epoch=epoch,
                         native_last_epoch=solver.last_epoch, seed=int(solver.cfg.seed), model='DEIM-D-FINE-S',
                         stage=('warmup' if epoch<4 else 'mosaic_mixup' if epoch<64 else 'cosine' if epoch<120 else 'final'),
                         ema=True, ema_updates=solver.ema.updates, score_floor=0.001,
                         postprocessor={'native':'PostProcessor','sigmoid':True,'top_k':300,'nms':False},
                         inference_precision='float32; no autocast; native torch backend',
                         numerical_backend={'torch':torch.__version__,
                             'cudnn':torch.backends.cudnn.version(),
                             'cudnn_deterministic':torch.backends.cudnn.deterministic,
                             'cudnn_benchmark':torch.backends.cudnn.benchmark,
                             'cuda_matmul_allow_tf32':torch.backends.cuda.matmul.allow_tf32,
                             'cudnn_allow_tf32':torch.backends.cudnn.allow_tf32},
                         box_metrics=stats, completed_at=datetime.now(timezone.utc).isoformat())
        candidate['improved'] = improves(candidate, self.best)
        if candidate['improved']:
            # Capture before native AP logic can reload best_stg1 and replace this EMA.
            state = {k:v.detach().cpu().clone() for k,v in solver.ema.module.state_dict().items()}
            name = f'ema_v{self.sequence:04d}_epoch{epoch:03d}.pth'
            atomic_save({'model':state, 'ema_updates':solver.ema.updates}, self.output / name)
            candidate.update(checkpoint=name, checkpoint_sha256=sha256(self.output/name))
            pred_name = f'val_v{self.sequence:04d}.json'
            records = [dict(r, **predictions[int(r['image_id'])]) for r in self.rows]
            atomic_json(self.output/pred_name, records)
            candidate['val_predictions'] = pred_name
            atomic_json(self.output/'selected.json', candidate)
            self.best = candidate
        with (self.output/'history.jsonl').open('a') as f:
            f.write(json.dumps(candidate, allow_nan=False)+'\n')
            f.flush()
            os.fsync(f.fileno())
        print('IMAGE_SELECTION '+json.dumps({k:candidate[k] for k in
              ['actual_epoch','validation_sequence','threshold','F1','FP','FN','improved']}), flush=True)


def validate_native_checkpoints(solver, control):
    """The complete state and the native stage-load files must share one boundary."""
    expected = control.get('native_checkpoints')
    assert expected and 'best_stg1.pth' in expected, 'missing native checkpoint identity in resume state'
    for name, digest in expected.items():
        assert name in ['best_stg1.pth','best_stg2.pth']
        path = solver.output_dir/name
        assert path.is_file() and sha256(path)==digest, ('native checkpoint boundary mismatch',name)


def save_complete(solver, epoch, top1, best_stat, best_stat_print, selection):
    """Save actual loop epoch, native counters and RNG after all stage logic."""
    state = solver.state_dict()
    state['project_resume'] = dict(completed_epoch=epoch, top1=top1,
                                  best_stat=best_stat, best_stat_print=best_stat_print,
                                  rng=rng_state(), ema_decay_attribute=solver.ema.decay,
                                  validation_sequence=selection.sequence,
                                  native_checkpoints={name:sha256(solver.output_dir/name)
                                      for name in ['best_stg1.pth','best_stg2.pth']
                                      if (solver.output_dir/name).is_file()})
    # A distinct path leaves native last/best files and their internal meaning intact.
    atomic_save(state, solver.output_dir/'resume_complete.pth')
    if epoch == solver.cfg.epoches-1:
        atomic_save(state, solver.output_dir/'final_training_state.pth')
    atomic_json(solver.output_dir/'progress.json',dict(phase='epoch_complete',epoch=epoch,
        validation_sequence=selection.sequence,updated_at=datetime.now(timezone.utc).isoformat()))

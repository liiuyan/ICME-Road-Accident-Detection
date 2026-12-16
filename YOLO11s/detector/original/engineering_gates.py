"""Independent boundary fixtures and native CPU recovery-state loading evidence."""
import argparse
import copy
import inspect
import itertools
import math
import shutil
from fractions import Fraction
from pathlib import Path
from types import SimpleNamespace

from common import ROOT, CODE, read, write, sha, policy, load_pt, state_sha, now


def selection_fixtures():
    from m0_selection import choose
    from context_or.metrics import select_threshold, binary_metrics
    import numpy as np
    count = 0
    values = (0.0, math.nextafter(0.001, 0.0), 0.001, math.nextafter(0.001, math.inf), 0.5, 1.0)
    for scores in itertools.product(values, repeat=3):
        for labels in itertools.product((0, 1), repeat=3):
            gates = [score > 0 for score in scores]
            candidates = sorted({0.001, *[s for s in scores if s > 0], math.nextafter(max(0.001, *scores), math.inf)})
            reference = []
            for threshold in candidates:
                positive = {i for i, score in enumerate(scores) if gates[i] and score >= threshold}
                truth = {i for i, label in enumerate(labels) if label}
                tp, fp, fn = len(positive & truth), len(positive - truth), len(truth - positive)
                f1 = Fraction(2 * tp, 2 * tp + fp + fn) if 2 * tp + fp + fn else Fraction(0)
                reference.append((f1, -fp, threshold))
            rank, actual = choose(labels, scores, gates)
            assert rank == max(reference)
            assert actual['threshold_hex'] == max(reference)[2].hex()
            # Original M1 arithmetic and candidate set must remain unchanged.
            cutoffs = np.unique(np.r_[np.nextafter(0.0, 1.0), np.array(scores)[gates], 1.0])
            ref_m1 = []
            for threshold in cutoffs:
                metric = binary_metrics(labels, np.array(gates) & (np.array(scores) >= threshold))
                ref_m1.append((metric['f1'], metric['recall'], metric['precision'], -float(threshold)))
            cutoff, _ = select_threshold(labels, scores, gates)
            assert cutoff.hex() == (-max(ref_m1)[3]).hex()
            count += 1
    assert choose([0], [1.0], [True])[1]['threshold'] > 1
    assert choose([1], [0.0], [False])[1]['tp'] == 0
    # Equal image decisions at different confidence scales: earlier epoch wins.
    a = choose([1, 0], [.2, .1], [True, True])
    b = choose([1, 0], [.9, .8], [True, True])
    assert a[0][:2] == b[0][:2] and b[0][2] > a[0][2]
    assert max(enumerate((a, b), start=1), key=lambda v: (*v[1][0][:2], -v[0]))[0] == 1
    # Fractions keep ordering even where independently rounded float F1 can tie.
    assert Fraction(2 * 10**16, 3 * 10**16) < Fraction(2 * 10**16 + 2, 3 * 10**16 + 2)
    return {'status': 'PASS', 'exhaustive_cases': count, 'cross_epoch_tie': 'earlier', 'sentinel_above_one': True}


def geometry_fixtures():
    import cv2
    import numpy as np
    import torch
    from ultralytics.data.augment import LetterBox
    from ultralytics.models.yolo.detect.predict import DetectionPredictor
    from native_adapter import mapping, RecordedPredictor
    from context_or.contracts import DetectionFrame
    from context_or.features import pool_context, feature_bounds
    assert RecordedPredictor.construct_result is DetectionPredictor.construct_result
    cases = []
    for h, w in ((201, 1001), (1001, 201), (333, 777), (777, 333), (639, 640), (640, 639), (641, 641)):
        image = np.arange(h * w * 3, dtype=np.uint8).reshape(h, w, 3)
        transformed = LetterBox(new_shape=(640, 640), auto=True, stride=32)(image=image)
        geometry = mapping((h, w), transformed.shape[:2])
        rh, rw = geometry['resize_hw']
        left, top, right, bottom = geometry['padding_ltrb']
        reference = cv2.resize(image, (rw, rh), interpolation=cv2.INTER_LINEAR)
        reference = cv2.copyMakeBorder(reference, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(114,114,114))
        assert np.array_equal(reference, transformed)
        if (h,w) == (201,1001):
            assert transformed.shape[:2] == (160,640) and top == 15
            native_top = round((160 - h * min(160 / h, 640 / w)) / 2 - .1)
            assert native_top == 16
        ih, iw = transformed.shape[:2]
        feature = torch.arange(2 * (ih // 8) * (iw // 8), dtype=torch.float32).reshape(2, ih // 8, iw // 8)
        for n in (0, 1, 5, 12, 13):
            boxes = torch.tensor([[0,0,w,h], [0,0,1,1], [w-1,h-1,w,h]] * 5, dtype=torch.float32)[:n]
            scores = torch.full((n,), .75)
            frame = DetectionFrame(boxes, scores, feature, (h,w), (ih,iw), tuple(geometry['scale_xy']), (left,top)).validate(image)
            pooled = pool_context(frame, storage_dtype='float32')
            assert pooled['mask'].sum().item() == min(n,12)
            assert pooled['context'].dtype == pooled['confidence'].dtype == torch.float32
            for index, box_index in enumerate(scores.argsort(descending=True)[:12].tolist()):
                pieces = []
                for expansion in (1.5,2.0):
                    x1,y1,x2,y2 = boxes[box_index].tolist()
                    cx,cy = (x1+x2)/2,(y1+y2)/2
                    dx,dy = max(.5,(x2-x1)*expansion/2), max(.5,(y2-y1)*expansion/2)
                    lo = (max(0,cx-dx),max(0,cy-dy))
                    hi = (min(w,cx+dx),min(h,cy+dy))
                    gain = min(640/h,640/w)
                    a = min(iw//8-1,max(0,math.floor((lo[0]*gain+left)/8)))
                    b = min(ih//8-1,max(0,math.floor((lo[1]*gain+top)/8)))
                    c = min(iw//8,max(a+1,math.ceil((hi[0]*gain+left)/8)))
                    d = min(ih//8,max(b+1,math.ceil((hi[1]*gain+top)/8)))
                    assert feature_bounds(frame, boxes[box_index], expansion) == (a,b,c,d)
                    pieces.append(feature[:,b:d,a:c].mean(dim=(1,2)))
                assert torch.equal(pooled['context'][index], torch.cat(pieces))
            cases.append({'hw':[h,w], 'candidate_count':n, 'geometry':geometry})
    return {'status':'PASS','cases':cases,'native_construct_result_unchanged':True}


def checkpoint_gate(run):
    import torch
    from ultralytics import YOLO
    from ultralytics.engine.trainer import BaseTrainer
    from ultralytics.utils.torch_utils import ModelEMA
    from detector_train import GuardedTrainer
    entries = read(run / 'CANDIDATES.json')
    evidence = []
    for item in entries:
        path = ROOT / item['path']
        assert sha(path) == item['sha256']
        checkpoint = load_pt(path)
        assert checkpoint['epoch'] == item['epoch'] - 1
        assert checkpoint['model'] is None and checkpoint['ema'] is not None
        assert checkpoint['optimizer'] is not None and checkpoint['scaler'] is not None
        assert next(checkpoint['ema'].parameters()).dtype == torch.float16
        model = YOLO(str(path)).model
        assert state_sha(model.state_dict()) == state_sha(copy.deepcopy(checkpoint['ema']).float().state_dict())
        # Run the actual official state restoration with identical parameter grouping.
        trainer = object.__new__(BaseTrainer)
        trainer.model = model
        trainer.args = SimpleNamespace(nc=1, warmup_bias_lr=0.0, close_mosaic=10, model=str(path))
        trainer.optimizer = trainer.build_optimizer(model, name='AdamW', lr=.002, momentum=.9, decay=.0005, iterations=4700)
        trainer.scaler = torch.amp.GradScaler('cuda', enabled=True)
        trainer.ema = ModelEMA(model)
        trainer.resume, trainer.epochs = True, 100
        trainer.resume_training(checkpoint)
        assert trainer.start_epoch == item['epoch']
        assert trainer.ema.updates == checkpoint['updates']
        assert state_sha(trainer.ema.ema.state_dict()) == state_sha(checkpoint['ema'].state_dict())
        assert trainer.scaler.state_dict() == checkpoint['scaler']
        restored = trainer.optimizer.state_dict()
        assert restored['param_groups'] == checkpoint['optimizer']['param_groups']
        for key, value in checkpoint['optimizer']['state'].items():
            for field, expected in value.items():
                actual = restored['state'][key][field]
                if torch.is_tensor(expected):
                    assert torch.equal(actual.cpu(), expected.to(actual.dtype).cpu())
                else:
                    assert actual == expected
        evidence.append({'path':item['path'],'sha256':item['sha256'],'human_epoch':item['epoch'],
                         'native_epoch':checkpoint['epoch'],'resume_start_epoch_zero_based':trainer.start_epoch,
                         'ema_dtype_on_disk':'float16','optimizer_states':len(restored['state'])})
    # Invoke the actual nonfinite guard; it must fail before native recovery.
    dummy = SimpleNamespace(loss=torch.tensor(float('nan')), fitness=.1, save_dir=ROOT/'verification/fault_injection')
    try:
        GuardedTrainer._handle_nan_recovery(dummy,0)
    except FloatingPointError:
        pass
    else:
        raise AssertionError('NaN guard did not stop')
    # Execute native OOM branch in isolation, fail if the protected path mutates batch.
    source = inspect.getsource(BaseTrainer._do_train)
    assert 'self._oom_retries >= 3' in source
    start = source.index('                    if epoch > self.start_epoch or self._oom_retries >= 3')
    end = source.index('                    self._oom_retries += 1',start)
    import textwrap
    branch = textwrap.dedent(source[start:end])
    protected = SimpleNamespace(start_epoch=0,_oom_retries=3,batch_size=16)
    raised = False
    try:
        try:
            raise torch.cuda.OutOfMemoryError('synthetic guard test')
        except torch.cuda.OutOfMemoryError:
            exec(branch, {'epoch':0,'self':protected,'RANK':-1})
    except torch.cuda.OutOfMemoryError:
        raised = True
    assert raised and protected.batch_size == 16
    free = shutil.disk_usage(ROOT).free
    candidate_budget = max(e['bytes'] for e in entries) * 300
    assert free > candidate_budget + 5 * 1024**3 + 5 * 1024**3
    return {'status':'PASS','checkpoints':evidence,'native_resume_limitation':'EMA and quantized optimizer, not continuous live state',
            'guards':{'nan':'actual fail before recovery','OOM':'actual native protected branch raises before batch mutation'},
            'disk':{'free_bytes':free,'300_candidates_bytes':candidate_budget,'reserve_bytes':5*1024**3,'additional_cache_archive_allowance_bytes':5*1024**3}}


def equal_nested(a,b):
    import numpy as np
    import torch
    if torch.is_tensor(a):
        assert torch.is_tensor(b) and a.dtype == b.dtype and torch.equal(a.cpu(),b.cpu())
    elif isinstance(a,np.ndarray):
        assert np.array_equal(a,b)
    elif isinstance(a,dict):
        assert a.keys() == b.keys()
        for key in a:
            equal_nested(a[key],b[key])
    elif isinstance(a,(list,tuple)):
        assert len(a) == len(b)
        for x,y in zip(a,b):
            equal_nested(x,y)
    else:
        assert a == b, (a,b)


def context_recovery(continuous, resumed):
    a,b = load_pt(continuous/'last_state.pt'),load_pt(resumed/'last_state.pt')
    equal_nested(a,b)
    history = a['history']
    assert len(history) >= 3
    assert any(r['alpha_tanh'] != 0 for r in history)
    assert any(any(v > 0 for k,v in r['first_step_gradients'].items() if k.startswith('context_mlp')) for r in history[1:])
    assert len({r['model_tensor_sha256'] for r in history}) == len(history)
    return {'status':'PASS','epochs':len(history),'exact_fields':list(a),'continuous_sha256':sha(continuous/'last_state.pt'),
            'resumed_sha256':sha(resumed/'last_state.pt'),'tensor_sha256':state_sha(a['current_model']),
            'alpha_nonzero':True,'subsequent_MLP_gradients_nonzero':True}


if __name__ == '__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--run',type=Path)
    p.add_argument('--continuous',type=Path)
    p.add_argument('--resumed',type=Path)
    a=p.parse_args()
    policy()
    if a.run:
        result={'time':now(),'selection':selection_fixtures(),'geometry':geometry_fixtures(),'checkpoint':checkpoint_gate(a.run.resolve())}
        result['status']='PASS'
        write(ROOT/'verification/ENGINEERING_BOUNDARIES.json',result)
    else:
        result=context_recovery(a.continuous,a.resumed)
        write(ROOT/'verification/CONTEXT_RECOVERY.json',result)
    print(result['status'],flush=True)

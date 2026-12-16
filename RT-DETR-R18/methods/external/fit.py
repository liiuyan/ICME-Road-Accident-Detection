"""Train one method with atomic per-epoch recovery and locked train/val back-evaluation."""
import hashlib
import json
import math
import os
import random

import numpy as np
import torch
from torch.utils.data import DataLoader

from cvpr_exp import optimization, training
from cvpr_exp.evaluation_rules import select_epoch, select_threshold
from heads import ABLATIONS, EXTERNAL, JOINT, LEGACY, SETS, SPACE
from heads import bilinear_descriptor, build, parameters, scores, training_loss
from outputs import PREDICTION_FIELDS, prediction_rows, summarize, write_csv
from adapters.features import verified_index, validate_grid
from layout import ROOT, read, sha, write

SCORING_BATCH = 8


def specification(name, seed, cfg):
    base = dict(method=name, seed=seed, detector_seed=seed, detector_sha256=cfg['checkpoint_sha256'])
    if name in LEGACY or name in JOINT:
        arm = LEGACY.get(name, 'G3')
        path = ROOT / 'configs/specs' / (f'R1__G3__d{seed}__h{seed}.json' if name in JOINT
                              else f'R2__{arm}__S1__d{seed}__h{seed}.json')
        return dict(**json.loads(path.read_text()), **{k: v for k, v in base.items()
                    if k != 'detector_seed'}, legacy_spec_sha256=sha(path))
    custom = {
        'aim': dict(optimizer='AdamW', lr=3e-4, weight_decay=1e-4),
        'bcnn': dict(optimizer='SGD', lr=.01, weight_decay=1e-4, momentum=.9),
        'dsmil': dict(optimizer='Adam', lr=1e-4, betas=[.5, .9], weight_decay=1e-3),
    }
    return dict(**base, round='R2', epochs=50 if name == 'dsmil' else 100,
                batch=1 if name == 'dsmil' else 64, microbatch=1 if name == 'dsmil' else 8,
                optimization=custom[name], schedule={'clock': 'epoch', 'min_lr': 5e-6} if name == 'dsmil' else None)


def optimizer(name, head, spec, training_size):
    if name in LEGACY:
        opt, scheduler, audit = optimization.build_optimizer(head, spec, training_size)
        return opt, scheduler, None, audit
    params = [p for p in head.parameters() if p.requires_grad]
    options = dict(spec.get('optimization', {}))
    kind = options.pop('optimizer', 'AdamW')
    if name in JOINT:
        options.update(lr=spec['lr'], weight_decay=1e-4, fused=False)
    opt = getattr(torch.optim, kind)(params, foreach=False, **options)
    epoch_schedule = None
    if name == 'dsmil':
        # The pinned author script steps cosine after each epoch.
        epoch_schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, spec['epochs'], eta_min=5e-6)
    return opt, None, epoch_schedule, {'optimizer': kind, 'options': options, 'schedule': spec.get('schedule')}


class FitData:
    def __init__(self, name, rows):
        self.name, self.rows = name, rows
        self.labels = [row['label'] for row in rows]
        self.targets = None
        self.features = []
        for row in rows:
            data = {k: row[k] for k in ('q', 's0')}
            if name in SETS:
                data['candidates'] = torch.as_tensor(row['candidates'], dtype=torch.float32).reshape(-1, 6)
            if name in JOINT:
                data['pooled'] = torch.as_tensor(row['pooled'], dtype=torch.float32)
            self.features.append(data)
        if name == 'swl_iou' and 'swl_targets' in rows[0]:
            self.targets = [torch.as_tensor(row['swl_targets'], dtype=torch.float32) for row in rows]

    def take(self, indices):
        if self.name in SPACE and 'descriptor' not in self.features[0]:
            return [dict(self.features[i], F=validate_grid(self.rows[i]['F_path'])) for i in indices]
        return [self.features[i] for i in indices]

    @torch.no_grad()
    def freeze_bilinear(self, device):
        for start in range(0, len(self.rows), SCORING_BATCH):
            indices = list(range(start, min(start + SCORING_BATCH, len(self.rows))))
            # Fixed RT-DETR grids have no gradient or augmentation. Cache the exact readout for this fit.
            grids = [validate_grid(self.rows[i]['F_path']) for i in indices]
            descriptor = bilinear_descriptor(torch.stack(grids).to(device)).cpu()
            for i, vector in zip(indices, descriptor):
                self.features[i]['descriptor'] = vector


def score_set(name, head, dataset):
    head.eval()
    values, gates = [], []
    batch = 1 if name in JOINT else SCORING_BATCH
    for start in range(0, len(dataset.rows), batch):
        subset = dataset.take(range(start, min(start + batch, len(dataset.rows))))
        predicted, eligible = scores(name, head, subset)
        values.extend(predicted)
        gates.extend(eligible)
    return values, gates


def completed(out, name, seed):
    marker = out / 'TRAIN_ACCEPTANCE.json'
    if not marker.exists():
        return None
    acceptance = json.loads(marker.read_text())
    assert acceptance['status'] == 'PASS' and acceptance['seed'] == seed and acceptance['method'] == name
    for relative, digest in acceptance['artifacts'].items():
        assert sha(out / relative) == digest, (out, relative)
    return acceptance


def fit(seed, name, job, out, device, cfg):
    if completed(out, name, seed):
        return
    training.setup(seed, device)
    spec = specification(name, seed, cfg)
    train_path, train_rows, train_audit = verified_index(job, cfg, seed, 'train')
    val_path, val_rows, val_audit = verified_index(job, cfg, seed, 'val')
    train, val = FitData(name, train_rows), FitData(name, val_rows)
    descriptor_seconds = 0.
    if name == 'bcnn':
        descriptor_start = training.phase_clock(device)
        print(f'd{seed} bcnn: computing frozen bilinear descriptors', flush=True)
        train.freeze_bilinear(device)
        val.freeze_bilinear(device)
        descriptor_seconds = training.phase_clock(device) - descriptor_start
    epochs, batch, micro = (spec[key] for key in ('epochs', 'batch', 'microbatch'))
    steps_per_epoch = math.ceil(len(train_rows) / batch)
    model = build(name, seed).to(device)
    trainable = [p for p in model.parameters() if p.requires_grad]
    opt, update_schedule, epoch_schedule, audit = optimizer(name, model, spec, len(train_rows))
    generator = torch.Generator().manual_seed(seed)
    loader = DataLoader(range(len(train_rows)), batch_size=batch, shuffle=True,
                        generator=generator, num_workers=0, drop_last=False)
    identity = dict(spec=spec, train_index_sha256=sha(train_path), val_index_sha256=sha(val_path),
                    source=read(job/'identity.json'), threshold_hex=cfg['threshold_hex'])
    identity_hash = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    current = out / 'current.pt'
    begin, updates, history, best = 1, 0, [], None
    if current.exists():
        cp = training.load(current)
        assert cp['identity_hash'] == identity_hash, f'resume identity changed at {out}'
        model.load_state_dict(cp['current'], strict=True)
        opt.load_state_dict(cp['optimizer'])
        if update_schedule:
            update_schedule.load_state_dict(cp['scheduler'])
        if epoch_schedule:
            epoch_schedule.load_state_dict(cp['scheduler'])
        training.restore_rng(cp['rng'], generator)
        begin, updates, history, best = cp['epoch'] + 1, cp['updates'], cp['history'], cp['best']
        print(f'd{seed} {name}: resume at epoch {begin}', flush=True)
    write(out / 'configuration.json', dict(**identity, optimizer_audit=audit, parameters=parameters(model)))
    torch.cuda.reset_peak_memory_stats()
    active_started = training.phase_clock(device)
    for epoch in range(begin, epochs + 1):
        started = training.phase_clock(device)
        model.train()
        order, loss_sum, epoch_updates = [], 0., 0
        lr_begin = [g['lr'] for g in opt.param_groups]
        for step, indexes in enumerate(loader):
            indices = indexes.tolist()
            order.extend(indices)
            opt.zero_grad(set_to_none=True)
            for substep, start in enumerate(range(0, len(indices), micro)):
                subset = indices[start:start + micro]
                training.reset_step(seed, epoch, step, substep, spec['round'])
                rows = train.take(subset)
                labels = [train.labels[i] for i in subset]
                targets = [train.targets[i] for i in subset] if train.targets is not None else None
                loss = training_loss(name, model, rows, labels, logical_n=len(indices), targets=targets,
                                     shuffle=name == 'swl_iou' and random.random() < .75)
                if loss is None:
                    continue
                if not torch.isfinite(loss):
                    raise FloatingPointError(f'{name} d{seed} epoch {epoch} step {step}: invalid loss')
                loss.backward()
                loss_sum += float(loss.detach())
            gradients = [p.grad for p in trainable if p.grad is not None]
            if not gradients:
                assert name == 'swl_iou'
                continue
            if any(not torch.isfinite(grad).all() for grad in gradients):
                raise FloatingPointError(f'{name} d{seed} epoch {epoch} step {step}: invalid gradient')
            opt.step()
            updates += 1
            epoch_updates += 1
            if update_schedule:
                update_schedule.step()
        if epoch_schedule:
            epoch_schedule.step()
        val_started = training.phase_clock(device)
        vals, gates = score_set(name, model, val)
        selected = select_threshold(val.labels, vals, gates)
        if best is None or select_epoch([best, dict(epoch=epoch, **selected)])['epoch'] == epoch:
            best = dict(epoch=epoch, model=training.state(model), scores=vals, eligible=gates, **selected)
        val_seconds = training.phase_clock(device) - val_started
        history.append(dict(epoch=epoch, train_seconds=val_started - started, val_seconds=val_seconds,
                            opportunities=steps_per_epoch, updates=epoch_updates, loss_sum=loss_sum,
                            learning_rates_start=lr_begin, learning_rates_end=[g['lr'] for g in opt.param_groups],
                            order_sha256=hashlib.sha256(np.asarray(order, dtype=np.int64).tobytes()).hexdigest(),
                            selected_epoch=best['epoch'], **selected))
        scheduler = update_schedule or epoch_schedule
        cp = dict(identity_hash=identity_hash, epoch=epoch, current=training.state(model), best=best,
                  optimizer=opt.state_dict(), scheduler=scheduler.state_dict() if scheduler else None,
                  history=history, updates=updates, rng=training.rng_state(generator))
        training.save(current, cp)
        write(out / 'history.json', history)
        print(f'd{seed} {name} epoch {epoch}/{epochs} train={val_started-started:.2f}s val={val_seconds:.2f}s '
              f'F1={selected["metrics"]["F1"]:.6f} best={best["epoch"]}', flush=True)

    assert updates == steps_per_epoch * epochs or name == 'swl_iou'
    cp = training.load(current)
    best = cp['best']
    fresh = build(name, seed).to(device)
    fresh.load_state_dict(best['model'], strict=True)
    replayed, eligible = score_set(name, fresh, val)
    assert replayed == best['scores'] and eligible == best['eligible']
    assert select_threshold(val.labels, replayed, eligible)['threshold_hex'] == best['threshold_hex']
    selected_file = out / 'selected.pt'
    training.save(selected_file, dict(method=name, seed=seed, spec=spec, identity_hash=identity_hash, best=best))
    selected_hash = sha(selected_file)
    write(out / 'selection.json', dict(epoch=best['epoch'], threshold=best['threshold'],
                                       threshold_hex=best['threshold_hex'], metrics=best['metrics'],
                                       selected_sha256=selected_hash))
    retry_backeval = training.phase_clock(device)
    result_files = ['configuration.json', 'current.pt', 'selected.pt', 'selection.json', 'history.json']
    if name in EXTERNAL:
        for split, dataset in (('train', train), ('val', val)):
            vals, gates = (replayed, eligible) if split == 'val' else score_set(name, fresh, dataset)
            rows = prediction_rows(name, seed, split, dataset.rows, vals, gates, best['threshold'], selected_hash, cfg=cfg)
            write_csv(out / f'{split}.predictions.csv', PREDICTION_FIELDS, rows)
            write(out / f'{split}.metrics.json', summarize(rows))
            result_files.extend((f'{split}.predictions.csv', f'{split}.metrics.json'))
    write(out / 'resources.json', dict(gpu=torch.cuda.get_device_name(0), torch=torch.__version__,
          python=os.sys.version, parameters=parameters(fresh), physical_batch=micro, effective_batch=batch,
          epochs=epochs, updates=updates, selected_epoch=best['epoch'],
          descriptor_seconds=descriptor_seconds, training_seconds=sum(r['train_seconds'] for r in history),
          validation_selection_seconds=sum(r['val_seconds'] for r in history),
          back_evaluation_seconds=training.phase_clock(device) - retry_backeval,
          latest_process_seconds=training.phase_clock(device) - active_started,
          peak_vram_bytes=torch.cuda.max_memory_allocated()))
    result_files.append('resources.json')
    write(out / 'TRAIN_ACCEPTANCE.json', dict(status='PASS', method=name, seed=seed, epoch_budget=epochs,
          updates=updates, independent_val_exact=True, artifacts={name: sha(out / name) for name in result_files}))
    print(f'd{seed} {name}: accepted', flush=True)

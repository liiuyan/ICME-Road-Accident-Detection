"""User-approved S1 recipes; explicit update-clock scheduling, never HPO.

Only round two uses these author-reference recipes. Round one and round three
retain their original AdamW configuration. Schedules use the full formal budget
even when a caller stops early for recovery; microbatches never advance them.
"""
import math


def recipe(arm):
    method = arm.split('-')[0]
    common = dict(betas=[.9, .999], eps=1e-8, amsgrad=False,
                  foreach=False, maximize=False)
    if method in ['P1', 'P3', 'P6']:
        lr = {'P1': .1, 'P3': .01, 'P6': .02}[method]
        result = dict(optimizer='SGD', lr=lr, weight_decay=1e-4,
                      momentum=.9, dampening=0., nesterov=False,
                      foreach=False, maximize=False, scheduler='constant')
        if method == 'P1':
            result.update(scheduler='linear_multistep', warmup_epochs=7,
                          warmup_start_ratio=0., milestones=[17, 34, 50, 67, 84], gamma=.1)
        elif method == 'P6':
            result.update(scheduler='linear_multistep', warmup_updates=500,
                          warmup_start_ratio=.001, milestones=[67, 92], gamma=.1)
        return result
    result = dict(common, optimizer='Adam', lr=5e-4,
                  weight_decay=1e-4, scheduler='constant')
    if method == 'P0':
        result.update(optimizer='AdamW', lr=3e-4, fused=False)
    elif method == 'P2':
        pass
    elif method == 'P4':
        result.update(lr=1e-4, scheduler='onecycle', decay_grouping='author_ndim1_or_bias',
                      pct_start=.2, anneal_strategy='cos', div_factor=25.,
                      final_div_factor=10000., cycle_momentum=True,
                      base_momentum=.85, max_momentum=.95, three_phase=False)
    elif method == 'P5':
        result.update(lr=1e-3, weight_decay=1e-7, eps=1e-3,
                      scheduler='multistep', milestones=[40, 80], gamma=.1)
    elif method == 'S7':
        result.update(lr=3e-3, weight_decay=0.)
    elif method == 'E8':
        result.update(optimizer='AdamW', lr=1e-3, weight_decay=.01,
                      fused=False, scheduler='cosine', eta_min=0.)
    else:
        raise ValueError('Unknown S1 method: ' + arm)
    return result


class UpdateSchedule:
    """One formal optimizer update is one scheduler tick, including warmup LR=0."""
    def __init__(self, optimizer, config, epochs, steps_per_epoch):
        import torch
        self.optimizer = optimizer
        self.config = dict(config)
        self.epochs = epochs
        self.steps_per_epoch = steps_per_epoch
        self.updates = 0
        self.native = None
        kind = config['scheduler']
        if kind == 'onecycle':
            keys = ['pct_start', 'anneal_strategy', 'div_factor', 'final_div_factor',
                    'cycle_momentum', 'base_momentum', 'max_momentum', 'three_phase']
            self.native = torch.optim.lr_scheduler.OneCycleLR(
                optimizer, max_lr=config['lr'], total_steps=epochs * steps_per_epoch,
                last_epoch=-1, **{k: config[k] for k in keys})
        elif kind == 'cosine':
            self.native = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer, T_max=epochs * steps_per_epoch, eta_min=config['eta_min'])
        else:
            self._apply()

    def _apply(self):
        c = self.config
        # Epoch m is completed after m*steps updates; the next update is in m+1.
        epoch = self.updates // self.steps_per_epoch + 1
        factor = c.get('gamma', 1.) ** sum(epoch > m for m in c.get('milestones', []))
        if c['scheduler'] == 'linear_multistep':
            length = c.get('warmup_updates', c.get('warmup_epochs', 0) * self.steps_per_epoch)
            start = c['warmup_start_ratio']
            factor *= start + (1. - start) * min(self.updates / length, 1.)
        for group in self.optimizer.param_groups:
            group['lr'] = c['lr'] * factor

    def step(self):
        self.updates += 1
        if self.native is not None:
            self.native.step()
        else:
            self._apply()

    def state_dict(self):
        return dict(config=self.config, epochs=self.epochs,
                    steps_per_epoch=self.steps_per_epoch, updates=self.updates,
                    native=self.native.state_dict() if self.native else None)

    def load_state_dict(self, state):
        for key in ['config', 'epochs', 'steps_per_epoch']:
            if state[key] != getattr(self, key):
                raise ValueError('Scheduler identity changed: ' + key)
        self.updates = state['updates']
        if self.native is not None:
            self.native.load_state_dict(state['native'])
        elif state['native'] is not None:
            raise ValueError('Unexpected native scheduler state')
        # Optimizer state restores the actual LR/beta1; never reset warmup here.


def build_optimizer(model, spec, training_size):
    import torch
    c = recipe(spec['arm'])
    if spec.get('candidate') != 'S1' or spec.get('optimization') != c or spec['lr'] != c['lr']:
        raise ValueError('S1 optimizer/config identity mismatch')
    named = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    if c.get('decay_grouping'):
        no_decay = [(n, p) for n, p in named if p.ndim == 1 or n.endswith('.bias')]
        decay = [(n, p) for n, p in named if not (p.ndim == 1 or n.endswith('.bias'))]
        groups = [dict(params=[p for _, p in no_decay], weight_decay=0.),
                  dict(params=[p for _, p in decay], weight_decay=c['weight_decay'])]
        group_names = [[n for n, _ in no_decay], [n for n, _ in decay]]
    else:
        groups = [dict(params=[p for _, p in named], weight_decay=c['weight_decay'])]
        group_names = [[n for n, _ in named]]
    keys = ['lr', 'foreach', 'maximize']
    if c['optimizer'] == 'SGD':
        keys += ['momentum', 'dampening', 'nesterov']
    else:
        keys += ['betas', 'eps', 'amsgrad']
        if c['optimizer'] == 'AdamW':
            keys += ['fused']
    kwargs = {k: tuple(c[k]) if k == 'betas' else c[k] for k in keys}
    opt = getattr(torch.optim, c['optimizer'])(groups, **kwargs)
    scheduler = UpdateSchedule(opt, c, spec['epochs'], math.ceil(training_size / spec['batch']))
    named_shapes = {n: list(p.shape) for n, p in named}
    audit = dict(recipe=c, parameter_groups=[
        dict(index=i, lr=g['lr'], weight_decay=g['weight_decay'],
             parameters=[dict(name=n, shape=named_shapes[n]) for n in group_names[i]])
        for i, g in enumerate(opt.param_groups)])
    return opt, scheduler, audit

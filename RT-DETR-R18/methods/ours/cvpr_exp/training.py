"""Checkpoint and deterministic training utilities from the executed experiment."""
import hashlib, os, random, time
from pathlib import Path
import numpy as np
import torch

def save(path,obj):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+'.partial')
    with open(tmp,'wb') as f:torch.save(obj,f);f.flush();os.fsync(f.fileno())
    os.replace(tmp,path)


def load(path):
    # Only campaign-owned, hash-verified artifacts; never untrusted checkpoints.
    return torch.load(path,map_location='cpu',weights_only=False)


def setup(seed,device):
    if device.startswith('cuda') and os.environ.get('CUBLAS_WORKSPACE_CONFIG')!=':4096:8':
        raise ValueError('Set CUBLAS_WORKSPACE_CONFIG before starting Python')
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    if torch.cuda.is_available():torch.cuda.manual_seed_all(seed)
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True);torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.allow_tf32=False;torch.backends.cuda.matmul.allow_tf32=False
    if hasattr(torch.backends.cuda,'enable_flash_sdp'):
        torch.backends.cuda.enable_flash_sdp(False);torch.backends.cuda.enable_mem_efficient_sdp(False)
        torch.backends.cuda.enable_math_sdp(True)
    if hasattr(torch.backends,'mha'):torch.backends.mha.set_fastpath_enabled(False)


def rng_state(generator):
    return dict(python=random.getstate(),numpy=np.random.get_state(),cpu=torch.get_rng_state(),
                cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],loader=generator.get_state())


def restore_rng(r,generator):
    random.setstate(r['python']);np.random.set_state(r['numpy']);torch.set_rng_state(r['cpu'])
    if r['cuda']:torch.cuda.set_rng_state_all(r['cuda'])
    generator.set_state(r['loader'])


def state(model):return {k:v.detach().cpu().clone() for k,v in model.state_dict().items()}


def phase_clock(device):
    # Charge pending CUDA work to the phase that issued it, before the timestamp.
    if device.startswith('cuda'):torch.cuda.synchronize(device)
    return time.monotonic()


def reset_step(seed,epoch,step,micro,round_name):
    value=(seed*10000000+epoch*1000+step if round_name!='R2' else
           int.from_bytes(hashlib.sha256(f'{seed}:{epoch}:{step}:{micro}'.encode()).digest()[:8],'little')%(2**31))
    torch.manual_seed(value)
    if torch.cuda.is_available():torch.cuda.manual_seed_all(value)

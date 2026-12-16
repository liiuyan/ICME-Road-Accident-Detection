"""User-approved evaluation-only FP32 math SDPA; restore every training flag on exit."""
from contextlib import contextmanager
import importlib.metadata
import torch

POLICY = {
    'sdpa_backend': 'math',
    'enable_flash': False,
    'enable_math': True,
    'enable_mem_efficient': False,
    'precision': 'FP32; CUDA autocast disabled',
    'scope': 'evaluation only; restore incoming backend flags before training',
    'approval': 'audit/evaluation_backend_approval_20260919.json',
}


def backend_flags():
    return {
        'flash': torch.backends.cuda.flash_sdp_enabled(),
        'math': torch.backends.cuda.math_sdp_enabled(),
        'efficient': torch.backends.cuda.mem_efficient_sdp_enabled(),
        'autocast': torch.is_autocast_enabled(),
        'cudnn_deterministic': torch.backends.cudnn.deterministic,
        'cudnn_benchmark': torch.backends.cudnn.benchmark,
        'cudnn_allow_tf32': torch.backends.cudnn.allow_tf32,
        'matmul_allow_tf32': torch.backends.cuda.matmul.allow_tf32,
    }


def software_versions():
    return {'torch': torch.__version__, 'torchvision': importlib.metadata.version('torchvision'),
            'cuda': torch.version.cuda, 'cudnn': torch.backends.cudnn.version()}


@contextmanager
def evaluation_backend():
    # Context managers also restore the incoming settings if evaluation raises.
    before = backend_flags()
    record = {'policy': POLICY.copy(), 'software': software_versions(), 'before': before}
    try:
        with torch.backends.cuda.sdp_kernel(enable_flash=False, enable_math=True,
                                            enable_mem_efficient=False):
            with torch.autocast(device_type='cuda', enabled=False):
                record['during'] = backend_flags()
                assert not record['during']['autocast']
                yield record
    finally:
        record['after'] = backend_flags()
        record['training_flags_restored'] = record['after'] == before
        assert record['training_flags_restored'], 'Evaluation leaked backend flags into training'

import random
from contextlib import contextmanager
import numpy as np
import torch

def backend():
    return dict(matmul_tf32=torch.backends.cuda.matmul.allow_tf32,
        cudnn_tf32=torch.backends.cudnn.allow_tf32,
        benchmark=torch.backends.cudnn.benchmark,
        cudnn_deterministic=torch.backends.cudnn.deterministic,
        deterministic_algorithms=torch.are_deterministic_algorithms_enabled(),
        mha_fastpath=torch.backends.mha.get_fastpath_enabled(),
        flash_sdp=torch.backends.cuda.flash_sdp_enabled(),
        math_sdp=torch.backends.cuda.math_sdp_enabled(),
        mem_efficient_sdp=torch.backends.cuda.mem_efficient_sdp_enabled())

def detector_domain(seed):
    # Preserve the original baseline's global policy, including enabled cuDNN TF32.
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(False)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.mha.set_fastpath_enabled(True)
    torch.backends.cuda.enable_flash_sdp(True)
    torch.backends.cuda.enable_math_sdp(True)
    torch.backends.cuda.enable_mem_efficient_sdp(True)
    return backend()

@contextmanager
def head_backend():
 b=backend()
 torch.use_deterministic_algorithms(True);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
 torch.backends.cudnn.benchmark=False;torch.backends.mha.set_fastpath_enabled(False)
 torch.backends.cuda.enable_flash_sdp(False);torch.backends.cuda.enable_mem_efficient_sdp(False);torch.backends.cuda.enable_math_sdp(True)
 try:yield
 finally:
  torch.use_deterministic_algorithms(b['deterministic_algorithms']);torch.backends.cuda.matmul.allow_tf32=b['matmul_tf32'];torch.backends.cudnn.allow_tf32=b['cudnn_tf32'];torch.backends.cudnn.benchmark=b['benchmark'];torch.backends.cudnn.deterministic=b['cudnn_deterministic'];torch.backends.mha.set_fastpath_enabled(b['mha_fastpath']);torch.backends.cuda.enable_flash_sdp(b['flash_sdp']);torch.backends.cuda.enable_mem_efficient_sdp(b['mem_efficient_sdp']);torch.backends.cuda.enable_math_sdp(b['math_sdp'])

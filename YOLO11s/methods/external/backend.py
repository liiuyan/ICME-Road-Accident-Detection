from contextlib import contextmanager
@contextmanager
def head_backend():
    """Use the common head math policy, then restore the native detector flags."""
    import torch
    flash=torch.backends.cuda.flash_sdp_enabled();memory=torch.backends.cuda.mem_efficient_sdp_enabled()
    math=torch.backends.cuda.math_sdp_enabled();mha=torch.backends.mha.get_fastpath_enabled()
    torch.backends.cuda.enable_flash_sdp(False);torch.backends.cuda.enable_mem_efficient_sdp(False)
    torch.backends.cuda.enable_math_sdp(True);torch.backends.mha.set_fastpath_enabled(False)
    try:yield
    finally:
        torch.backends.cuda.enable_flash_sdp(flash);torch.backends.cuda.enable_mem_efficient_sdp(memory)
        torch.backends.cuda.enable_math_sdp(math);torch.backends.mha.set_fastpath_enabled(mha)

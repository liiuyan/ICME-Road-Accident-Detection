"""Fit the paper's dual-pooling head on every image in the native feature index."""
from layout import ROOT
from deim_fit import fit


def fit_g3(seed, job, cfg, out, device):
    # The original experiment calls this arm "ungated". The CLI and output folder use "ours".
    fit("ungated", seed, job, ROOT / "configs", out, device, cfg)

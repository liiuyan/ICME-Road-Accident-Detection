"""Optional detector SDKs are imported only when constructing their adapters."""
from pathlib import Path

from context_or.io import load_symbol, read_json


def create_adapter(config_path, device="cpu"):
    path = Path(config_path).resolve()
    config = read_json(path)
    kwargs = dict(config.get("kwargs", {}))
    if "checkpoint" in kwargs and kwargs["checkpoint"] is not None:
        kwargs["checkpoint"] = str((path.parent / kwargs["checkpoint"]).resolve())
    kwargs["device"] = device
    return load_symbol(config["factory"])(**kwargs)


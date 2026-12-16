"""Check the Python/CUDA environment against the original detector training record."""
from importlib import metadata
from pathlib import Path
import hashlib
import json
import platform
import torch

here = Path(__file__).resolve().parent
expected = json.loads((here / "versions.json").read_text())
actual = {name: metadata.version(name) for name in ("torch","torchvision","ultralytics","numpy")}
actual["python"] = platform.python_version()
for name,value in actual.items():
    print(f"{name}: {value} (paper: {expected[name]})")
source = metadata.distribution("ultralytics").locate_file("ultralytics")
mismatch = [p for p,h in expected["official_source_sha256"].items()
            if hashlib.sha256((source/p).read_bytes()).hexdigest()!=h]
print("CUDA:", torch.cuda.is_available(), torch.cuda.get_device_name() if torch.cuda.is_available() else "")
if mismatch or any(actual[k]!=expected[k] for k in actual) or not torch.cuda.is_available():
    raise SystemExit("Environment differs from the original CUDA run: " + ", ".join(mismatch))


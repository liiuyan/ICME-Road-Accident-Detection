"""Connect native EfficientDet training, validation selection and the released EMA."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

from layout import ROOT, SHARED_DATA, read, sha, write


def link(source, target):
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.is_symlink() and target.resolve() == source.resolve():
        return
    target.symlink_to(source, target_is_directory=source.is_dir())


def native_gpu_uuid():
    # The original training script binds its subprocess to one physical GPU.
    # Resolve the user's visible CUDA device 0 in the current allocation.
    import torch
    uuid = getattr(torch.cuda.get_device_properties(0), "uuid", None)
    if uuid is not None:
        text = str(uuid)
        return text if text.startswith(("GPU-", "MIG-")) else "GPU-" + text
    index = torch.cuda._get_nvml_device_index(0)
    return subprocess.check_output(
        ["nvidia-smi", "-i", str(index), "--query-gpu=uuid", "--format=csv,noheader"], text=True
    ).strip()


def prepare(job, data, seed, released, *, train):
    root = job / "native"
    code = root / "code"
    code.mkdir(parents=True, exist_ok=True)
    # Preserve the seed-specific source and its original relative import layout.
    for src in (ROOT / "detector/protocol" / f"seed{seed}").glob("*.py"):
        shutil.copyfile(src, code / src.name)
    link(ROOT / "detector/vendor/efficientdet-pytorch", code / "efficientdet-pytorch")
    link(data / "difficult_v2", root / "data/difficult_v2")
    link(data / "final_test", root / "data/最终测试集")
    for name in ("train", "val", "test", "final_test"):
        for suffix in (".json", "_manifest.json"):
            link(SHARED_DATA / "efficientdet_d2" / (name + suffix), root / "data" / (name + suffix))
    identity = {k:released[k] for k in ("source_commit", "protocol_sha256", "public_rules")}
    identity.update(seed=seed, run_id=f"efficientdet-d2-seed{seed}")
    if train:
        identity["gpu_assignment"] = {"uuid":native_gpu_uuid()}
        asset = read(ROOT / "environment/initial-weight.json")
        initial = ROOT / "checkpoints/initial" / asset["file"]
        if sha(initial) != asset["sha256"]:
            raise ValueError("COCO initialization weight checksum differs")
        link(initial, root / "weights/torch/hub/checkpoints" / initial.name)
    write(root / "identity/run.json", identity)
    return root, identity


def train_detector(root, identity):
    out = root / "formal"
    complete = out / "training_complete.json"
    history = out / "image_selection/history.jsonl"
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=identity["gpu_assignment"]["uuid"],
               OMP_NUM_THREADS="4", MKL_NUM_THREADS="4", PYTHONUNBUFFERED="1")

    def invoke(script, *args):
        subprocess.run([sys.executable, "-B", str(root / "code" / script),
                        "--phase", "formal", "--batch", "16", *args],
                       cwd=root / "code", env=env, check=True)

    if not complete.exists():
        args = ["--val-batch", "16"]
        if out.exists():
            state = out / "resume.pth"
            if not state.is_file():
                raise ValueError("No complete recovery checkpoint. Start a fresh run with a new --output.")
            import torch
            checkpoint = torch.load(state, map_location="cpu", weights_only=False)
            # timm stores its zero-based epoch. Avoid replaying an already appended validation.
            epochs = [json.loads(line)["epoch"] for line in history.read_text().splitlines()]
            if epochs != list(range(checkpoint["epoch"] + 1)):
                raise ValueError("Validation history and detector recovery checkpoint differ. Use a new --output.")
            del checkpoint
            args += ["--resume", str(state)]
        invoke("baseline.py", *args)
    record = read(complete)
    epochs = [json.loads(line)["completed_epochs"] for line in history.read_text().splitlines()]
    if not record["formal_complete"] or record["completed_epochs"] != 160 or epochs != list(range(1, 161)):
        raise ValueError("The detector must complete the 160-epoch validation schedule.")
    selected = read(out / "image_selection/best.json")
    weight = Path(selected["checkpoint"])
    if not weight.is_relative_to(out) or sha(weight) != selected["checkpoint_sha256"]:
        raise ValueError("Missing or invalid EMA selected by this run")
    reload_dir = out / "reload_verification"
    if not (reload_dir / "evaluation_complete.json").is_file():
        invoke("evaluate.py", "--only-val")
    replay = read(reload_dir / "val_reload_check.json")
    if (replay["checkpoint_sha256"] != selected["checkpoint_sha256"] or replay["n"] != 636
            or not replay["counts_identical"] or replay["maximum_score_difference"] > 1e-7):
        raise ValueError("Reloaded detector disagrees with its original validation selection.")
    return selected, weight


def detector(route, seed, job, data):
    folder = ROOT / f"checkpoints/detector/seed{seed}"
    released = read(folder / "selection.json")
    root, identity = prepare(job, data, seed, released, train=route=="full")
    if route == "full":
        selected, weight = train_detector(root, identity)
    else:
        selected, weight = released, folder / "selected_ema.pth"
    if (selected["seed"] != seed or sha(weight) != selected["checkpoint_sha256"]
            or selected["threshold"] != float.fromhex(selected["threshold_hex"])):
        raise ValueError("Selected detector, validation threshold or seed does not match.")
    cfg = {k:selected[k] for k in ("threshold", "threshold_hex", "checkpoint_sha256", "completed_epochs")}
    if route == "from-detector":
        cfg["frozen_state_sha256"] = released["frozen_state_sha256"]
    return dict(cfg, seed=seed, model="EfficientDet-D2", native_root=str(root), checkpoint=str(weight))


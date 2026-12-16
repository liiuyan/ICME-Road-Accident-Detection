"""Resolve the published overlay, then load or train the detector for one seed."""
import json
import os
from pathlib import Path
import subprocess
import sys

import yaml
from layout import ANNOTATIONS, ROOT, read, sha, write


def configure(seed, job, data, output_dir):
    """Only file locations change in the archived per-seed training overlay."""
    template = ROOT / f"configs/detector/seed{seed}.yml"
    cfg = yaml.safe_load(template.read_text())
    cfg["__include__"] = [str((template.parent / p).resolve()) for p in cfg["__include__"]]
    cfg["output_dir"] = str(output_dir)
    initial = ROOT / cfg["ViTAdapter"]["weights_path"]
    pins = read(ROOT / "environment/files.sha256.json")
    if sha(initial) != pins[str(initial.relative_to(ROOT))]:
        raise ValueError("The ECViT backbone initialization differs from the published weight")
    cfg["ViTAdapter"]["weights_path"] = str(initial)
    for split in ("train", "val"):
        dataset = cfg[split + "_dataloader"]["dataset"]
        dataset["img_folder"] = str(data / dataset["img_folder"])
        dataset["ann_file"] = str(ANNOTATIONS / Path(dataset["ann_file"]).name)
    path = job / "detector-config.yml"
    path.write_text(yaml.safe_dump(cfg, sort_keys=False))
    return path


def native_training(seed, job, data):
    parent = job / "detector"
    parent.mkdir(exist_ok=True)
    attempts = sorted(parent.glob("attempt-*"))
    previous = attempts[-1] if attempts else None
    if previous is not None and (previous / "trained.json").is_file():
        attempt = previous
    else:
        # The native last checkpoint stops advancing after the augmentation transition.
        # Keep incomplete runs intact, including their checkpoints and validation logs.
        attempt = parent / f"attempt-{len(attempts) + 1:06d}"
        attempt.mkdir()
    weights = attempt / "run"
    config = configure(seed, job, data, weights)
    done = attempt / "trained.json"
    if not done.is_file():
        source = ROOT / "detector/vendor"
        env = dict(os.environ, HF_HOME=str(job / "cache/huggingface"),
                   TORCH_HOME=str(job / "cache/torch"), PYTHONUNBUFFERED="1")
        subprocess.run([sys.executable, "-B", str(source / "train.py"), "-c", str(config),
                        "--use-amp", "--seed", str(seed), "--device", "cuda:0"],
                       cwd=source, env=env, check=True)
        with (weights / "log.txt").open() as f:
            epochs = [json.loads(line)["epoch"] for line in f if line.strip()]
        if epochs != list(range(74)):
            raise ValueError("The native trainer did not complete the 74 paper epochs")
        write(done, dict(seed=seed, epochs=74))
    from detector.selection import select_detector
    selection = select_detector(seed, config, weights, attempt / "selection")
    return config, selection, weights / (selection["name"] + ".pth")


def detector(route, seed, job, data):
    if route == "from-detector":
        folder = ROOT / f"checkpoints/detector/seed{seed}"
        weight = folder / "selected.pth"
        selection = read(folder / "selection.json")
        config = configure(seed, job, data, job / "detector")
    elif route == "full":
        config, selection, weight = native_training(seed, job, data)
    else:
        raise ValueError(route)
    if (selection["seed"] != seed or sha(weight) != selection["checkpoint_sha256"]
            or selection["threshold_hex"] != selection["threshold"].hex()):
        raise ValueError(f"Invalid ECDet-S detector selection for seed {seed}")
    return dict(selection, checkpoint=str(weight), yaml=str(config))

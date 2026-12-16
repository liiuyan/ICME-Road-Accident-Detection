"""Run the original 100-epoch YOLO11s trainer and 100-candidate image-level selector."""
from pathlib import Path
import json
import os
import shutil
import subprocess
import sys
from layout import ROOT, SHARED_DATA, read, sha


def asset_link(source, dest):
    dest.parent.mkdir(parents=True, exist_ok=True)
    if not dest.exists():
        dest.symlink_to(source.resolve(), target_is_directory=source.is_dir())


def prepare(root, data):
    source = ROOT / "detector/original"
    code = root / "code"
    shutil.copytree(source, code, dirs_exist_ok=True, ignore=shutil.ignore_patterns("__pycache__"))
    assets = code / "assets"
    for name in ("FORMAL_START_GATES.json", "DATA_VERIFIED.json"):
        asset_link(ROOT / "detector/verification" / name, root / "verification" / name)
    for name in ("DATA_MANIFEST.json", "label_identity.csv"):
        asset_link(SHARED_DATA / name, assets / name)
    initial = {"yolo11s.pt":"85a76fe86dd8afe384648546b56a7a78580c7cb7b404fc595f97969322d502d5",
               "yolo26n.pt":"9b09cc8bf347f0fc8a5f7657480587f25db09b34bf33b0652110fb03a8ad4fef"}
    for name, expected in initial.items():
        if sha(ROOT / "checkpoints/initial" / name) != expected:
            raise ValueError(f"Initialization or AMP-check weight differs: {name}")
        # Ultralytics searches its working directory for the AMP-check model.
        asset_link(ROOT / "checkpoints/initial" / name, (assets if name == "yolo11s.pt" else root) / name)
    asset_link(ROOT / "configs/detector/official_default.yaml", assets / "official_default.yaml")
    # Keep YOLO's generated label caches in this run, separate from the sealed dataset.
    train_root = root / "data/difficult_v2"
    train_root.mkdir(parents=True, exist_ok=True)
    samples = read(SHARED_DATA / "DATA_MANIFEST.json")["rows"]
    for item in samples:
        if item["dataset"] != "difficult_v2":
            continue
        # Keep real split directories for YOLO's path-based label lookup. The verified
        # images (including intact JPEGs) can be linked across filesystems and seeds.
        relative = Path(item["relative_path"])
        asset_link(data / relative, root / "data" / relative)
    for split in ("train", "val", "test"):
        # YOLO writes labels/train.cache alongside the split, in this run's own directory.
        asset_link(data / "difficult_v2/labels" / split, train_root / "labels" / split)
    (assets / "data.yaml").write_text("path: " + json.dumps(str(train_root)) +
                                     "\ntrain: images/train\nval: images/val\nnames: {0: accident}\n")
    return code


def detector(route, seed, job, data):
    if route == "from-detector":
        folder = ROOT / f"checkpoints/detector/seed{seed}"
        selection = read(folder / "selection.json")
        weight = folder / "selected.pt"
    else:
        root = job / "detector"
        code = prepare(root, data)
        finished = sorted(root.glob("runs/attempt-*/TRAIN_COMPLETE.json"))
        if finished:
            run = finished[-1].parent
        else:
            # A failed historical YOLO run must keep its last complete epoch and evidence.
            number = len(list(root.glob("runs/attempt-*"))) + 1
            run = root / "runs" / f"attempt-{number:04}"
            training_env = dict(os.environ, OMP_NUM_THREADS="8", MKL_NUM_THREADS="8", OPENBLAS_NUM_THREADS="1")
            subprocess.run([sys.executable, str(code / "detector_train.py"), "--seed", str(seed),
                            "--name", run.name], cwd=root, env=training_env, check=True)
        seal = run / "m0_selection/FROZEN_M0.json"
        if not seal.exists():
            subprocess.run([sys.executable, str(code / "m0_selection.py"), "--run", str(run)],
                           cwd=root, check=True)
        selection = read(seal)
        weight = root / selection["checkpoint"]
    if sha(weight) != selection["checkpoint_sha256"] or selection["seed"] != seed:
        raise ValueError("Detector checkpoint does not match its selection")
    return {"path": str(weight), "detector_seed": seed, "checkpoint_sha256": selection["checkpoint_sha256"],
            "threshold_hex": selection["threshold_hex"], "threshold": float.fromhex(selection["threshold_hex"])}


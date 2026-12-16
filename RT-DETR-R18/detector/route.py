"""Resolve the original training recipe and the validation-selected accident detector."""
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import yaml
from layout import ROOT, SHARED_DATA, read, sha, write

VENDOR = ROOT / "detector/vendor"
ANNOTATIONS = SHARED_DATA / "rtdetr_r18"
INITIAL = ROOT / "checkpoints/initial/rtdetr_r18vd_dec3_6x_coco_from_paddle.pth"
INITIAL_SHA = "3ba8b5c909c9a1c4f21e96d0a7251ab1a485093955ca327d0061fef8d33c66f0"


def configuration(seed, job, data, output):
    recipe = yaml.safe_load((ROOT / f"configs/detector/seed{seed}.yml").read_text())
    recipe["__include__"] = [str(VENDOR / "configs" / p) for p in recipe["__include__"]]
    recipe["output_dir"] = str(output)
    for split in ("train", "val"):
        recipe[split + "_dataloader"]["dataset"].update(
            img_folder=str(data / "difficult_v2"), ann_file=str(ANNOTATIONS / f"{split}.coco.json"))
    path = job / "native.yml"
    # The native YAML loader reads JSON-style 1e-05 literals as strings.
    # Let the YAML emitter preserve optimizer learning rates as floats.
    pending = path.with_suffix(".yml.tmp")
    pending.write_text(yaml.safe_dump(recipe, sort_keys=False), encoding="utf-8")
    pending.replace(path)
    return path


def checked_selection(seed, meta, path):
    if (meta["seed"] != seed or meta["model"] != "RT-DETR-R18" or not meta["ema"]
            or meta["validation_images"] != 636 or meta["threshold"] != float.fromhex(meta["threshold_hex"])
            or sha(path) != meta["checkpoint_sha256"]):
        raise ValueError(f"Invalid detector or threshold: {path}")
    return dict(meta, checkpoint=str(path))


def detector(route, seed, job, data):
    if route == "from-detector":
        folder = ROOT / f"checkpoints/detector/seed{seed}"
        selected = checked_selection(seed, read(folder/"selection.json"), folder/"selected_ema.pth")
        cfg = configuration(seed, job, data, job)
    else:
        receipt = job / "detector-completed.json"
        prior = read(receipt) if receipt.is_file() else None
        attempt = job / "detector-attempt.json"
        previous = Path(read(attempt)["run"]) if attempt.is_file() else None
        if prior:
            out = Path(prior["run"])
        elif previous and (previous / "checkpoint.pth").is_file():
            out, flag, state = previous, "-r", previous / "checkpoint.pth"
        else:
            out = Path(tempfile.mkdtemp(dir=job, prefix="training-"))
            flag, state = "-t", INITIAL
            if sha(INITIAL) != INITIAL_SHA:
                raise ValueError("COCO initialization hash mismatch")
            (out/"data").mkdir()
            (out/"data/derived").symlink_to(ANNOTATIONS, target_is_directory=True)
            write(attempt, {"run": str(out)})
        cfg = configuration(seed, job, data, out)
        if not prior and not (out/"epoch_0071.json").is_file():
            # Each seed uses the launcher and solver from its own original run.
            scripts = ROOT / "detector/original"
            env = dict(os.environ, RTDETR_RUN_ROOT=str(out), PYTHONPATH=str(scripts),
                       OMP_NUM_THREADS="4", MKL_NUM_THREADS="4", PYTHONDONTWRITEBYTECODE="1")
            env.pop("CUBLAS_WORKSPACE_CONFIG", None)
            subprocess.run([sys.executable, "-B", str(scripts/f"seed{seed}/protocol_train.py"),
                            "-c", str(cfg), flag, str(state), "--seed", str(seed), "--stage", "formal"],
                           cwd=out, env=env, check=True)
        if len(list((out/"image_selection/history").glob("*.json"))) != 72 or not (out/"epoch_0071.json").is_file():
            raise ValueError("Incomplete 72-epoch detector training")
        meta = read(out/"image_selection/best.json")
        selected = checked_selection(seed, meta, out/meta["checkpoint"])
        if prior and prior["sha256"] != selected["checkpoint_sha256"]:
            raise ValueError("Completed detector changed")
        write(receipt, {"run": str(out), "sha256": selected["checkpoint_sha256"]})
    return dict(selected, config=str(cfg))
